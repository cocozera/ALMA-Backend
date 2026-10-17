# API HTTP de ALMA (FastAPI).

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager

import anyio
import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from alma_api import configuracion, limites, registro
from alma_api.dependencias import usuario_opcional
from alma_api.routers import auth as auth_router
from alma_api.routers import cuenta as cuenta_router
from alma_api.routers import metricas as metricas_router
from alma_api.routers import usuario as usuario_router
from alma_db import escaneos as repo_escaneos
from alma_db import models, retencion
from alma_db.database import PERSISTIR, get_db, verificar_esquema
from alma_model.pipeline import (
    Campo, Identificacion, UMBRAL_DEFAULT, _modelos, fusionar, marcar_lectura_clara,
)
from alma_ocr.ocr_easy import identificar_desde_array_easy as identificar_desde_array


@asynccontextmanager
async def lifespan(app: FastAPI):
    registro.configurar()
    configuracion.verificar()
    limpieza = None
    if PERSISTIR:
        verificar_esquema()
        limpieza = asyncio.create_task(_limpieza_diaria())
    else:
        print("[ALMA] ALMA_PERSISTIR=0 — modo sin persistencia: no se escribe "
              "nada en la base y los endpoints de cuenta responden 503.")
    yield
    if limpieza is not None:
        limpieza.cancel()


async def _limpieza_diaria() -> None:
    # Arranca unos minutos después de levantar la API y repite una vez por día.
    await asyncio.sleep(300)
    while True:
        try:
            escaneos, enlaces = await anyio.to_thread.run_sync(retencion.limpiar_ahora)
            registro.log.info("retencion escaneos_borrados=%d enlaces_borrados=%d",
                              escaneos, enlaces)
        except Exception as e:  # noqa: BLE001
            registro.log.error("retencion fallo: %s", e.__class__.__name__)
        await asyncio.sleep(24 * 60 * 60)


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
    # En producción no se publica el mapa de la API.
    docs_url=None if configuracion.PRODUCCION else "/docs",
    redoc_url=None if configuracion.PRODUCCION else "/redoc",
    openapi_url=None if configuracion.PRODUCCION else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=configuracion.ORIGENES,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(usuario_router.router)
app.include_router(metricas_router.router)
app.include_router(cuenta_router.router)
app.include_router(cuenta_router.android)

TIPOS_IMAGEN = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_IMAGENES = 3

# OCR fuera del event loop y de a uno: no frena al resto de la API ni duplica memoria.
_limite_ocr: anyio.CapacityLimiter | None = None


def _limitador_ocr() -> anyio.CapacityLimiter:
    global _limite_ocr
    if _limite_ocr is None:
        _limite_ocr = anyio.CapacityLimiter(1)
    return _limite_ocr


# Esquemas de respuesta

class CampoResp(BaseModel):
    valor: str | None  # texto a verbalizar; null si no fue confiable
    confianza: float  # 0-1
    texto_ocr: str  # lo que el OCR leyó, para trazabilidad
    verificado: bool  # se pudo contrastar contra el registro oficial?

    @classmethod
    def desde(cls, campo: Campo | None) -> "CampoResp | None":
        if campo is None:
            return None
        return cls(valor=campo.valor, confianza=round(campo.confianza, 4),
                   texto_ocr=campo.texto_ocr, verificado=campo.verificado)


class Respuesta(BaseModel):
    confiable: bool  # True solo si no hubo alertas NI advertencias
    nivel: str  # "completo" | "parcial" | "insuficiente": cuánto se pudo leer
    estado: str
    titulo_estado: str  # rótulo corto del resultado, para encabezar la pantalla
    mensaje: str  # frase lista para verbalizar (ver nota abajo)
    marca: CampoResp | None
    droga: CampoResp | None
    dosis: CampoResp | None
    alertas: list[str]  # falta información: pedir nueva captura de ese campo
    advertencias: list[str]  # hay información, pero sin poder confirmarla
    # Por cada dato que falta, el motivo: no_esta, no_registrado o dudoso.
    faltantes: dict[str, str]
    confianza_ocr: float  # calidad de lectura del motor OCR, 0-100
    texto_ocr: str  # texto crudo completo del OCR
    escaneo_id: int | None = None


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
            faltantes=ident.faltantes,
            confianza_ocr=round(conf_ocr, 1),
            texto_ocr=texto,
            escaneo_id=escaneo_id,
        )


# Endpoints

@app.get("/salud", summary="Estado del servicio")
def salud() -> dict:
    m = _modelos()
    return {
        "estado": "ok",
        "entorno": configuracion.ENTORNO,
        "version": os.getenv("ALMA_VERSION", "local"),
        "clases_clasificador": len(m["clases"]),
        "umbral_default": UMBRAL_DEFAULT,
        "persistencia": PERSISTIR,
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
    request: Request = None,
    usuario: models.Usuario | None = Depends(usuario_opcional),
    db: Session | None = Depends(get_db),
) -> Respuesta:
    # Recibe una o varias fotos de una caja y devuelve la identificación.
    if len(imagen) > MAX_IMAGENES:
        raise HTTPException(
            status_code=413,
            detail=f"Máximo {MAX_IMAGENES} imágenes por consulta.",
        )

    limites.ESCANEO.verificar(f"usuario:{usuario.id}" if usuario else f"ip:{limites.ip(request)}")
    limites.COLA_OCR.entrar()
    inicio = time.perf_counter()
    lecturas: list[tuple[Identificacion, str]] = []
    textos: list[str] = []
    confianzas: list[float] = []
    try:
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

            parcial, texto_img, conf_img = await anyio.to_thread.run_sync(
                identificar_desde_array, arr, umbral, preprocesar,
                limiter=_limitador_ocr(),
            )
            lecturas.append((parcial, texto_img))
            textos.append(texto_img)
            confianzas.append(conf_img)
    finally:
        limites.COLA_OCR.salir()

    ident = fusionar(lecturas, umbral)
    texto = "\n".join(textos)
    conf_ocr = max(confianzas) if confianzas else 0.0
    marcar_lectura_clara(ident, texto, conf_ocr)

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
        except SQLAlchemyError:
            db.rollback()
            registro.log.exception("no se pudo guardar el escaneo")

    registro.escaneo(
        ident,
        fotos=len(imagen),
        segundos=time.perf_counter() - inicio,
        con_cuenta=usuario is not None,
        guardado=escaneo_id is not None,
    )

    return Respuesta.desde(ident, texto, conf_ocr, escaneo_id)


