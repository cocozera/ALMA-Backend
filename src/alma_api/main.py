# API HTTP de ALMA (FastAPI).

from __future__ import annotations

from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from alma_api import configuracion, debug_log
from alma_api.dependencias import usuario_opcional
from alma_api.routers import auth as auth_router
from alma_api.routers import metricas as metricas_router
from alma_api.routers import usuario as usuario_router
from alma_db import escaneos as repo_escaneos
from alma_db import models
from alma_db.database import PERSISTIR, get_db, verificar_esquema
from alma_model.pipeline import (
    Campo, Identificacion, UMBRAL_DEFAULT, _modelos, fusionar, marcar_lectura_clara,
)
# Motor OCR de producción: EasyOCR (deep learning), superior a Tesseract en la
# lectura de logotipos de marca (ver notebook 07_comparacion_ocr). Rinde mejor
# sin preprocesamiento (recibe la foto a color).
from alma_ocr.ocr_easy import identificar_desde_array_easy as identificar_desde_array


@asynccontextmanager
async def lifespan(app: FastAPI):
    # En producción, se niega a arrancar con valores de desarrollo (clave de
    # firma, CORS abierto, contraseña de la base, registro de diagnóstico).
    configuracion.verificar()
    # El esquema lo gestiona Alembic (alembic upgrade head). Acá solo se
    # comprueba que la base esté al día, para fallar al arrancar con un mensaje
    # claro y no en el primer request.
    if PERSISTIR:
        verificar_esquema()
    else:
        # Se avisa fuerte: si no, es fácil pasar una tarde probando y descubrir
        # después que ningún escaneo quedó registrado.
        print("[ALMA] ALMA_PERSISTIR=0 — modo sin persistencia: no se escribe "
              "nada en la base y los endpoints de cuenta responden 503.")
    if debug_log.ACTIVO:
        print(f"[ALMA] ALMA_DEBUG_LOG=1 — registro de diagnóstico activo en "
              f"{debug_log.ARCHIVO}. Desactivarlo antes de producción.")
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
# desarrollo se permite cualquier origen; en producción se restringe al de la app
# con ALMA_ORIGENES (ver alma_api/configuracion.py).
app.add_middleware(
    CORSMiddleware,
    allow_origins=configuracion.ORIGENES,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(usuario_router.router)
app.include_router(metricas_router.router)

TIPOS_IMAGEN = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_BYTES = 15 * 1024 * 1024  # 15 MB
# Varias tomas del mismo envase: cada una cuesta una pasada de OCR, que es la
# etapa lenta del pipeline. Tres alcanzan para cubrir frente y laterales.
MAX_IMAGENES = 3


# Esquemas de respuesta

class CampoResp(BaseModel):
    valor: str | None  # texto a verbalizar; null si no fue confiable
    confianza: float  # 0-1
    texto_ocr: str  # lo que el OCR leyó, para trazabilidad
    verificado: bool  # ¿se pudo contrastar contra el registro oficial?

    @classmethod
    def desde(cls, campo: Campo | None) -> "CampoResp | None":
        if campo is None:
            return None
        return cls(valor=campo.valor, confianza=round(campo.confianza, 4),
                   texto_ocr=campo.texto_ocr, verificado=campo.verificado)


class Respuesta(BaseModel):
    # Tres niveles de certeza para que la app elija cómo verbalizar:
    #   confiable=True                    -> se comunica sin reservas
    #   advertencias no vacías            -> se comunica agregando la salvedad
    #   alertas no vacías                 -> falta ese dato, pedir nueva captura
    # Los dos últimos pueden darse a la vez (un campo leído sin verificar y otro
    # que no se pudo leer).
    confiable: bool  # True solo si no hubo alertas NI advertencias
    nivel: str  # "completo" | "parcial" | "insuficiente": cuánto se pudo leer
    # Los dos ejes anteriores resumidos, para que la app no los recombine:
    # "reconocido" | "sin_confirmar" | "incompleto" | "ilegible".
    estado: str
    titulo_estado: str  # rótulo corto del resultado, para encabezar la pantalla
    mensaje: str  # frase lista para verbalizar (ver nota abajo)
    marca: CampoResp | None
    droga: CampoResp | None
    dosis: CampoResp | None
    alertas: list[str]  # falta información: pedir nueva captura de ese campo
    advertencias: list[str]  # hay información, pero sin poder confirmarla
    confianza_ocr: float  # calidad de lectura del motor OCR, 0-100
    texto_ocr: str  # texto crudo completo del OCR
    # Id del escaneo guardado en el historial, para que la app pueda reportarlo
    # desde el resultado mismo (POST /usuario/escaneos/{id}/reporte). null si no
    # se guardó: consulta anónima, ALMA_PERSISTIR=0 o falla al guardar.
    escaneo_id: int | None = None

    # `mensaje` es el camino principal para la app: ya combina los datos leídos,
    # las salvedades y lo que falta, con las unidades expandidas para el lector de
    # voz. Los campos estructurados quedan disponibles para componer distinto
    # (por ejemplo, repetir solo la dosis a pedido del usuario).

    @classmethod
    def desde(
        cls, ident: Identificacion, texto: str, conf_ocr: float,
        escaneo_id: int | None = None,
    ) -> "Respuesta":
        return cls(
            confiable=ident.confiable,
            nivel=ident.nivel,
            estado=ident.estado,
            titulo_estado=ident.titulo_estado,
            mensaje=ident.mensaje,
            marca=CampoResp.desde(ident.marca),
            droga=CampoResp.desde(ident.droga),
            dosis=CampoResp.desde(ident.dosis),
            alertas=ident.alertas,
            advertencias=ident.advertencias,
            confianza_ocr=round(conf_ocr, 1),
            texto_ocr=texto,
            escaneo_id=escaneo_id,
        )


# Endpoints

@app.get("/salud", summary="Estado del servicio")
def salud() -> dict:
    # Verifica que los modelos estén cargados y el servicio operativo.
    # Informa además en qué modo corre: la app puede así avisar que las cuentas
    # no están disponibles antes de mostrar una pantalla de login que fallaría.
    m = _modelos()
    return {
        "estado": "ok",
        "entorno": configuracion.ENTORNO,
        "clases_clasificador": len(m["clases"]),
        "umbral_default": UMBRAL_DEFAULT,
        "persistencia": PERSISTIR,
        "registro_debug": debug_log.ACTIVO,
    }


@app.post("/identificar", response_model=Respuesta, summary="Identificar medicamento")
async def identificar_endpoint(
    imagen: list[UploadFile] = File(
        ...,
        description="Foto del frente de la caja. Se puede repetir el campo para "
        "enviar varias tomas del mismo envase: se combinan quedándose con la "
        "mejor lectura de cada dato.",
    ),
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
    db: Session | None = Depends(get_db),
) -> Respuesta:
    # Recibe una o varias fotos de una caja y devuelve la identificación.
    if len(imagen) > MAX_IMAGENES:
        raise HTTPException(
            status_code=413,
            detail=f"Máximo {MAX_IMAGENES} imágenes por consulta.",
        )

    lecturas: list[tuple[Identificacion, str]] = []
    textos: list[str] = []
    confianzas: list[float] = []
    for archivo in imagen:
        if archivo.content_type not in TIPOS_IMAGEN:
            raise HTTPException(
                status_code=415,
                detail=f"Tipo no soportado: {archivo.content_type}. Usar JPEG, PNG o WebP.",
            )
        datos = await archivo.read()
        if not datos:
            raise HTTPException(status_code=400, detail="La imagen está vacía.")
        if len(datos) > MAX_BYTES:
            raise HTTPException(status_code=413, detail="La imagen supera los 15 MB.")

        arr = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen.")

        parcial, texto_img, conf_img = identificar_desde_array(arr, umbral, preprocesar)
        lecturas.append((parcial, texto_img))
        textos.append(texto_img)
        confianzas.append(conf_img)

    ident = fusionar(lecturas, umbral)
    # Con varias tomas se informa el texto de todas (trazabilidad) y la mejor
    # confianza de lectura, que es la que representa a la captura que aportó más.
    texto = "\n".join(textos)
    conf_ocr = max(confianzas) if confianzas else 0.0
    marcar_lectura_clara(ident, texto, conf_ocr)

    # Registro de diagnóstico SOLO PARA PRUEBAS (texto OCR crudo + resultado).
    # Desactivado salvo que ALMA_DEBUG_LOG=1. Ver alma_api/debug_log.py.
    debug_log.registrar(texto, conf_ocr, ident)

    # Si hay usuario autenticado se guarda el resultado estructurado. Ni la imagen
    # ni el texto crudo del OCR se persisten: el texto es dato de salud y puede
    # incluir el nombre impreso del paciente (decisión de privacidad, oct 2026).
    # Sin token la consulta es anónima y no deja rastro; con ALMA_PERSISTIR=0
    # tampoco se guarda nada aunque haya sesión (db llega en None).
    escaneo_id: int | None = None
    if usuario is not None and db is not None:
        try:
            escaneo = repo_escaneos.registrar(
                db,
                usuario.id,
                ident,
                cantidad_imagenes=len(imagen),
            )
            db.commit()
            escaneo_id = escaneo.id
        except SQLAlchemyError as e:
            # El historial es secundario: la identificación ya está hecha y es lo
            # que el usuario necesita escuchar. Un problema al registrarla no
            # puede costarle el resultado, así que se avisa y se sigue.
            db.rollback()
            print(f"[ALMA] no se pudo guardar el escaneo del usuario "
                  f"{usuario.id}: {e}")

    return Respuesta.desde(ident, texto, conf_ocr, escaneo_id)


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
