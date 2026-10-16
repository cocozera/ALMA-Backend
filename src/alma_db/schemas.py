# Esquemas Pydantic de la API de usuarios (validación de entrada/salida).

from __future__ import annotations

from datetime import datetime

from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator


LARGO_MINIMO_CONTRASENA = 6
# bcrypt no acepta más de 72 bytes; una letra con tilde ocupa dos.
LARGO_MAXIMO_CONTRASENA = 72


def contrasena_demasiado_larga(password: str) -> bool:
    return len(password.encode()) > LARGO_MAXIMO_CONTRASENA


class RegistroReq(BaseModel):
    email: EmailStr
    password: str = Field(min_length=LARGO_MINIMO_CONTRASENA, max_length=LARGO_MAXIMO_CONTRASENA)
    nombre: str = Field(min_length=1, max_length=120)
    apellido: str = Field(min_length=1, max_length=120)

    @field_validator("email")
    @classmethod
    def _minusculas(cls, v: str) -> str:
        # Sin esto, "Ramiro@x.com" y "ramiro@x.com" serían dos cuentas distintas.
        return v.lower()

    @field_validator("password")
    @classmethod
    def _entra_en_bcrypt(cls, v: str) -> str:
        if contrasena_demasiado_larga(v):
            raise ValueError("la contraseña es demasiado larga")
        return v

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


class OlvideReq(BaseModel):
    email: EmailStr

    @field_validator("email")
    @classmethod
    def _minusculas(cls, v: str) -> str:
        return v.lower()


class EnlaceReq(BaseModel):
    token: str = Field(max_length=200)


class EnlaceVigenteResp(BaseModel):
    email: EmailStr


class NuevaContrasenaReq(EnlaceReq):
    password: str = Field(min_length=LARGO_MINIMO_CONTRASENA, max_length=LARGO_MAXIMO_CONTRASENA)

    @field_validator("password")
    @classmethod
    def _entra_en_bcrypt(cls, v: str) -> str:
        if contrasena_demasiado_larga(v):
            raise ValueError("la contraseña es demasiado larga")
        return v


class TokenResp(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UsuarioResp(BaseModel):
    id: int
    email: EmailStr
    nombre: str
    apellido: str
    rol: str  # usuario | admin
    email_confirmado: bool

    model_config = {"from_attributes": True}

    @classmethod
    def desde(cls, usuario) -> "UsuarioResp":
        return cls(
            id=usuario.id, email=usuario.email, nombre=usuario.nombre,
            apellido=usuario.apellido, rol=usuario.rol,
            email_confirmado=usuario.email_confirmado_en is not None,
        )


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
    marca: str | None
    droga: str | None
    dosis: str | None
    campos: list[EscaneoCampoResp]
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
    # La app reporta con un solo botón ("todo"); el detalle por campo es opcional.
    campo: Literal["marca", "droga", "dosis", "todo"] = "todo"
