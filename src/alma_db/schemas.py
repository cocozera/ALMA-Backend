# Esquemas Pydantic de la API de usuarios (validación de entrada/salida).

from __future__ import annotations

from datetime import datetime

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


class PreferenciasReq(BaseModel):
    velocidad_voz: float = Field(1.0, ge=0.5, le=2.0)
    idioma: str = Field("es-AR", max_length=10)
    tamano_texto: str = Field("normal", max_length=20)


class PreferenciasResp(PreferenciasReq):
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
    # Vínculo con el catálogo oficial; null si el medicamento no está registrado
    # o si la lectura no alcanzó para identificar una única fila.
    medicamento_id: int | None
    # Accesos directos: el detalle completo está en "campos", pero la vista de
    # historial solo necesita estos tres valores.
    marca: str | None
    droga: str | None
    dosis: str | None
    campos: list[EscaneoCampoResp]

    @classmethod
    def desde(cls, escaneo) -> "EscaneoResp":
        por_tipo = {c.tipo: c.valor for c in escaneo.campos}
        return cls(
            id=escaneo.id,
            fecha=escaneo.fecha,
            nivel=escaneo.nivel,
            confiable=escaneo.confiable,
            cantidad_imagenes=escaneo.cantidad_imagenes,
            medicamento_id=escaneo.medicamento_id,
            marca=por_tipo.get("marca"),
            droga=por_tipo.get("droga"),
            dosis=por_tipo.get("dosis"),
            campos=[EscaneoCampoResp.model_validate(c) for c in escaneo.campos],
        )


# --- Medicamentos guardados ---

class GuardadoReq(BaseModel):
    marca: str | None = Field(None, max_length=200)
    droga: str | None = Field(None, max_length=200)
    dosis: str | None = Field(None, max_length=100)
    alias: str | None = Field(None, max_length=120)
    notas: str | None = None


class GuardadoResp(GuardadoReq):
    id: int
    medicamento_id: int | None
    creado_en: datetime

    model_config = {"from_attributes": True}


# --- Catálogo oficial ---

class MedicamentoResp(BaseModel):
    id: int
    nombre_comercial: str
    principio_activo: str
    dosis: str | None
    forma: str | None
    presentacion: str | None
    laboratorio: str | None

    model_config = {"from_attributes": True}
