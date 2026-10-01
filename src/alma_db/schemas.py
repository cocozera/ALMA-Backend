# Esquemas Pydantic de la API de usuarios (validación de entrada/salida).

from __future__ import annotations

from datetime import datetime

from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegistroReq(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    nombre: str = Field(min_length=1, max_length=120)
    apellido: str = Field(min_length=1, max_length=120)

    @field_validator("email")
    @classmethod
    def _minusculas(cls, v: str) -> str:
        # Sin esto, "Ramiro@x.com" y "ramiro@x.com" serían dos cuentas distintas.
        return v.lower()

    @field_validator("nombre", "apellido")
    @classmethod
    def _sin_espacios(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("no puede estar vacío")
        return v


class LoginReq(BaseModel):
    email: EmailStr
    password: str

    @field_validator("email")
    @classmethod
    def _minusculas(cls, v: str) -> str:
        return v.lower()


class TokenResp(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UsuarioResp(BaseModel):
    id: int
    email: EmailStr
    nombre: str
    apellido: str

    model_config = {"from_attributes": True}


# --- Historial de escaneos ---

class EscaneoCampoResp(BaseModel):
    tipo: str  # marca | droga | dosis
    valor: str | None
    confianza: float
    verificado: bool  # ¿se pudo contrastar contra el registro oficial?

    model_config = {"from_attributes": True}


class EscaneoResp(BaseModel):
    id: int
    fecha: datetime
    nivel: str  # completo | parcial | insuficiente
    confiable: bool
    cantidad_imagenes: int
    # Accesos directos: el detalle completo está en "campos", pero la vista de
    # historial solo necesita estos tres valores.
    marca: str | None
    droga: str | None
    dosis: str | None
    campos: list[EscaneoCampoResp]
    # En desuso: siempre null en escaneos nuevos (el texto OCR ya no se guarda).
    # Se mantiene para no cambiar el contrato con la aplicación.
    texto_ocr: str | None
    # Nulos mientras el usuario no haya reportado el escaneo como incorrecto.
    reportado_en: datetime | None
    reporte_campo: str | None

    @classmethod
    def desde(cls, escaneo) -> "EscaneoResp":
        por_tipo = {c.tipo: c.valor for c in escaneo.campos}
        return cls(
            id=escaneo.id,
            fecha=escaneo.fecha,
            nivel=escaneo.nivel,
            confiable=escaneo.confiable,
            cantidad_imagenes=escaneo.cantidad_imagenes,
            marca=por_tipo.get("marca"),
            droga=por_tipo.get("droga"),
            dosis=por_tipo.get("dosis"),
            campos=[EscaneoCampoResp.model_validate(c) for c in escaneo.campos],
            texto_ocr=escaneo.texto_ocr,
            reportado_en=escaneo.reportado_en,
            reporte_campo=escaneo.reporte_campo,
        )


# --- Reporte de un escaneo incorrecto ---

class ReporteReq(BaseModel):
    # Qué dato señala el usuario como equivocado. Es un conjunto cerrado y no
    # texto libre: dirige el diagnóstico sin abrir la puerta a que la persona
    # escriba datos de su medicación.
    campo: Literal["marca", "droga", "dosis", "todo"]
