"""Esquemas Pydantic de la API de usuarios (validación de entrada/salida)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class RegistroReq(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    nombre: str = Field(min_length=1, max_length=120)


class LoginReq(BaseModel):
    email: EmailStr
    password: str


class TokenResp(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UsuarioResp(BaseModel):
    id: int
    email: EmailStr
    nombre: str

    model_config = {"from_attributes": True}


class PreferenciasReq(BaseModel):
    velocidad_voz: float = Field(1.0, ge=0.5, le=2.0)
    idioma: str = Field("es-AR", max_length=10)
    tamano_texto: str = Field("normal", max_length=20)


class PreferenciasResp(PreferenciasReq):
    model_config = {"from_attributes": True}


class HistorialResp(BaseModel):
    id: int
    fecha: datetime
    marca: str | None
    droga: str | None
    dosis: str | None
    confiable: bool

    model_config = {"from_attributes": True}


class GuardadoReq(BaseModel):
    marca: str | None = Field(None, max_length=200)
    droga: str | None = Field(None, max_length=200)
    dosis: str | None = Field(None, max_length=100)
    alias: str | None = Field(None, max_length=120)
    notas: str | None = None


class GuardadoResp(GuardadoReq):
    id: int
    creado_en: datetime

    model_config = {"from_attributes": True}
