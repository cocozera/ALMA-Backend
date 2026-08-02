"""API HTTP de ALMA (FastAPI).

Expone el pipeline del backend para que la aplicación Android (Flutter) lo
consuma: recibe la foto de una caja de medicamento y devuelve la identificación
estructurada (marca, principio activo y dosis) con las confianzas y las alertas
de relectura.

Endpoints:
    GET  /salud          estado del servicio y modelos cargados
    POST /identificar    recibe una imagen (multipart) y devuelve la identificación

Ejecución (desde la raíz del repo):
    PYTHONPATH=src .venv/bin/uvicorn alma_api.main:app --reload

Documentación interactiva: http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from alma_api.dependencias import usuario_opcional
from alma_api.routers import auth as auth_router
from alma_api.routers import usuario as usuario_router
from alma_db import models
from alma_db.database import crear_tablas, get_db
from alma_model.pipeline import Campo, Identificacion, UMBRAL_DEFAULT, _modelos
# Motor OCR de producción: EasyOCR (deep learning), superior a Tesseract en la
# lectura de logotipos de marca (ver notebook 07_comparacion_ocr). Rinde mejor
# sin preprocesamiento (recibe la foto a color).
from alma_ocr.ocr_easy import identificar_desde_array_easy as identificar_desde_array


@asynccontextmanager
async def lifespan(app: FastAPI):
    crear_tablas()  # crea las tablas de usuario si no existen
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

app.include_router(auth_router.router)
app.include_router(usuario_router.router)

TIPOS_IMAGEN = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_BYTES = 15 * 1024 * 1024  # 15 MB


# ---------------------------------------------------------------------------
# Esquemas de respuesta
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/salud", summary="Estado del servicio")
def salud() -> dict:
    """Verifica que los modelos estén cargados y el servicio operativo."""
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
    """Recibe la foto de una caja y devuelve la identificación del medicamento.

    Cada campo (marca, droga, dosis) se acepta solo si supera el umbral de
    confianza; si no, se devuelve `valor: null` y una alerta pidiendo repetir la
    captura. La dosis, además, se valida contra el registro oficial (ANMAT/PAMI).

    Funciona con o sin sesión: si el request trae un token válido, la
    identificación se guarda en el historial del usuario (solo el resultado
    estructurado, nunca la imagen ni el texto OCR).
    """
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

    # Si hay usuario autenticado, se guarda solo el resultado estructurado.
    # La imagen y el texto OCR crudo NO se persisten (dato de salud sensible).
    if usuario is not None:
        db.add(models.Historial(
            usuario_id=usuario.id,
            marca=ident.marca.valor if ident.marca else None,
            droga=ident.droga.valor if ident.droga else None,
            dosis=ident.dosis.valor if ident.dosis else None,
            confiable=ident.confiable,
        ))
        db.commit()

    return Respuesta.desde(ident, texto, conf_ocr)
