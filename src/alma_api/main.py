# API HTTP de ALMA (FastAPI).

from __future__ import annotations

from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from alma_api import debug_log
from alma_api.dependencias import usuario_opcional
from alma_api.routers import auth as auth_router
from alma_api.routers import catalogo as catalogo_router
from alma_api.routers import usuario as usuario_router
from alma_db import escaneos as repo_escaneos
from alma_db import models
from alma_db.database import get_db, verificar_esquema
from alma_model.pipeline import Campo, Identificacion, UMBRAL_DEFAULT, _modelos
# Motor OCR de producción: EasyOCR (deep learning), superior a Tesseract en la
# lectura de logotipos de marca (ver notebook 07_comparacion_ocr). Rinde mejor
# sin preprocesamiento (recibe la foto a color).
from alma_ocr.ocr_easy import identificar_desde_array_easy as identificar_desde_array


@asynccontextmanager
async def lifespan(app: FastAPI):
    # El esquema lo gestiona Alembic (alembic upgrade head). Acá solo se
    # comprueba que la base esté al día, para fallar al arrancar con un mensaje
    # claro y no en el primer request.
    verificar_esquema()
    yield


app = FastAPI(
    title="ALMA — API de identificación de medicamentos",
    description=(
        "Backend de A.L.M.A. (Asistente de Lectura de Medicamentos Accesible). "
        "Identifica medicamentos comercializados en Argentina a partir de una "
        "foto de su envase, para personas con discapacidad visual o dificultades "
        "lectoras."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

# CORS: la app Flutter en web (navegador) llama a la API desde otro origen. En
# desarrollo se permite cualquier origen; en producción se restringe al de la app.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(usuario_router.router)
app.include_router(catalogo_router.router)

TIPOS_IMAGEN = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_BYTES = 15 * 1024 * 1024  # 15 MB


# Esquemas de respuesta

class CampoResp(BaseModel):
    valor: str | None  # texto a verbalizar; null si no fue confiable
    confianza: float  # 0-1
    texto_ocr: str  # lo que el OCR leyó, para trazabilidad

    @classmethod
    def desde(cls, campo: Campo | None) -> "CampoResp | None":
        if campo is None:
            return None
        return cls(valor=campo.valor, confianza=round(campo.confianza, 4),
                   texto_ocr=campo.texto_ocr)


class Respuesta(BaseModel):
    confiable: bool  # True si no hubo ninguna alerta
    marca: CampoResp | None
    droga: CampoResp | None
    dosis: CampoResp | None
    alertas: list[str]  # mensajes de relectura para el usuario
    confianza_ocr: float  # calidad de lectura de Tesseract, 0-100
    texto_ocr: str  # texto crudo completo del OCR

    @classmethod
    def desde(cls, ident: Identificacion, texto: str, conf_ocr: float) -> "Respuesta":
        return cls(
            confiable=ident.confiable,
            marca=CampoResp.desde(ident.marca),
            droga=CampoResp.desde(ident.droga),
            dosis=CampoResp.desde(ident.dosis),
            alertas=ident.alertas,
            confianza_ocr=round(conf_ocr, 1),
            texto_ocr=texto,
        )


# Endpoints

@app.get("/salud", summary="Estado del servicio")
def salud() -> dict:
    # Verifica que los modelos estén cargados y el servicio operativo.
    m = _modelos()
    return {
        "estado": "ok",
        "clases_clasificador": len(m["clases"]),
        "umbral_default": UMBRAL_DEFAULT,
    }


@app.post("/identificar", response_model=Respuesta, summary="Identificar medicamento")
async def identificar_endpoint(
    imagen: UploadFile = File(..., description="Foto del frente de la caja"),
    umbral: float = Query(
        UMBRAL_DEFAULT, ge=0.0, le=1.0,
        description="Umbral de confianza para aceptar cada campo (0-1).",
    ),
    preprocesar: bool = Query(
        False,
        description="Aplicar preprocesamiento de imagen (OpenCV) antes del OCR. "
        "Por defecto desactivado: EasyOCR rinde mejor con la foto a color.",
    ),
    usuario: models.Usuario | None = Depends(usuario_opcional),
    db: Session = Depends(get_db),
) -> Respuesta:
    # Recibe la foto de una caja y devuelve la identificación del medicamento.
    if imagen.content_type not in TIPOS_IMAGEN:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo no soportado: {imagen.content_type}. Usar JPEG, PNG o WebP.",
        )
    datos = await imagen.read()
    if not datos:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")
    if len(datos) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="La imagen supera los 15 MB.")

    arr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")

    ident, texto, conf_ocr = identificar_desde_array(arr, umbral, preprocesar)

    # Registro de diagnóstico SOLO PARA PRUEBAS (texto OCR crudo + resultado).
    # Desactivado salvo que ALMA_DEBUG_LOG=1. Ver alma_api/debug_log.py.
    debug_log.registrar(texto, conf_ocr, ident)

    # Si hay usuario autenticado, se guarda solo el resultado estructurado.
    # La imagen y el texto OCR crudo NO se persisten (dato de salud sensible).
    if usuario is not None:
        # En esta rama el endpoint recibe una sola foto. La columna admite más
        # porque la multi-captura ya existe en la rama validacion-flexible: al
        # unir las dos, acá va len(imagen).
        repo_escaneos.registrar(db, usuario.id, ident, cantidad_imagenes=1)
        db.commit()

    return Respuesta.desde(ident, texto, conf_ocr)


@app.get("/debug/escaneos", summary="[PRUEBAS] Últimos escaneos guardados")
def debug_escaneos(n: int = Query(50, ge=1, le=500)) -> dict:
    # Herramienta temporal de diagnóstico: devuelve los últimos escaneos
    # (texto OCR crudo + resultado). Solo funciona con ALMA_DEBUG_LOG=1.
    if not debug_log.ACTIVO:
        raise HTTPException(
            status_code=404,
            detail="Registro de escaneos desactivado (definir ALMA_DEBUG_LOG=1).",
        )
    escaneos = debug_log.leer_ultimos(n)
    return {"cantidad": len(escaneos), "escaneos": escaneos}
