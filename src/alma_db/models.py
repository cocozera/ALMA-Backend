"""Modelos ORM de la base de datos de usuarios.

PRIVACIDAD (decisión de diseño): los datos de medicamentos de una persona son
datos de salud, categoría "sensible" según la Ley 25.326 de Protección de Datos
Personales (Argentina). Por eso:

- NO se almacenan las imágenes de los envases capturados.
- NO se almacena el texto crudo del OCR.
- Solo se guarda el resultado estructurado y mínimo (marca, droga, dosis), que es
  lo único necesario para las funciones de historial y medicamentos guardados.

Esta minimización de datos está reflejada directamente en el esquema: no existe
ninguna columna para imágenes ni para texto OCR.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from alma_db.database import Base


def _ahora() -> datetime:
    return datetime.now(timezone.utc)


class Usuario(Base):
    __tablename__ = "usuarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    nombre: Mapped[str] = mapped_column(String(120))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_ahora)

    preferencias: Mapped["Preferencias"] = relationship(
        back_populates="usuario", uselist=False, cascade="all, delete-orphan"
    )
    historial: Mapped[list["Historial"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )
    guardados: Mapped[list["Guardado"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )


class Preferencias(Base):
    """Ajustes de accesibilidad del usuario (voz, texto)."""

    __tablename__ = "preferencias"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id"), unique=True)
    velocidad_voz: Mapped[float] = mapped_column(Float, default=1.0)
    idioma: Mapped[str] = mapped_column(String(10), default="es-AR")
    tamano_texto: Mapped[str] = mapped_column(String(20), default="normal")

    usuario: Mapped["Usuario"] = relationship(back_populates="preferencias")


class Historial(Base):
    """Registro de un medicamento identificado. Sin imagen ni texto OCR."""

    __tablename__ = "historial"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id"), index=True)
    fecha: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_ahora)
    marca: Mapped[str | None] = mapped_column(String(200), nullable=True)
    droga: Mapped[str | None] = mapped_column(String(200), nullable=True)
    dosis: Mapped[str | None] = mapped_column(String(100), nullable=True)
    confiable: Mapped[bool] = mapped_column(Boolean, default=False)

    usuario: Mapped["Usuario"] = relationship(back_populates="historial")


class Guardado(Base):
    """Medicamento que el usuario guarda para acceso rápido ("mis medicamentos")."""

    __tablename__ = "guardados"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id"), index=True)
    marca: Mapped[str | None] = mapped_column(String(200), nullable=True)
    droga: Mapped[str | None] = mapped_column(String(200), nullable=True)
    dosis: Mapped[str | None] = mapped_column(String(100), nullable=True)
    alias: Mapped[str | None] = mapped_column(String(120), nullable=True)
    notas: Mapped[str | None] = mapped_column(Text, nullable=True)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_ahora)

    usuario: Mapped["Usuario"] = relationship(back_populates="guardados")
