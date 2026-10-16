from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from alma_db.database import Base

TIPOS_CAMPO = ("marca", "droga", "dosis")
NIVELES = ("completo", "parcial", "insuficiente")
# Qué dato señaló el usuario como incorrecto al reportar un escaneo.
CAMPOS_REPORTE = ("marca", "droga", "dosis", "todo")
ROLES = ("usuario", "admin")
TIPOS_ENLACE = ("confirmar", "contrasena")


def _en(columna: str, valores: tuple[str, ...]) -> str:
    return f"{columna} IN (" + ", ".join(f"'{v}'" for v in valores) + ")"


class Usuario(Base):
    __tablename__ = "usuarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    nombre: Mapped[str] = mapped_column(String(120))
    apellido: Mapped[str] = mapped_column(String(120))
    # Solo un admin ve las métricas; se asigna desde el servidor (alma_db.hacer_admin).
    rol: Mapped[str] = mapped_column(String(10), default="usuario", server_default="usuario")
    # Nulo hasta que la persona toca el enlace del mail; la cuenta funciona igual.
    email_confirmado_en: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Los tokens emitidos antes de esta fecha ya no sirven; se fija al cambiar la contraseña.
    sesiones_desde: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    escaneos: Mapped[list["Escaneo"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )
    enlaces: Mapped[list["EnlaceEmail"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint("email = lower(email)", name="ck_usuario_email_minuscula"),
        CheckConstraint(_en("rol", ROLES), name="ck_usuario_rol"),
    )


class Escaneo(Base):

    __tablename__ = "escaneos"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(
        ForeignKey("usuarios.id", ondelete="CASCADE")
    )
    fecha: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # Cuánto se pudo leer: completo (los tres campos), parcial o insuficiente.
    nivel: Mapped[str] = mapped_column(String(20))
    confiable: Mapped[bool] = mapped_column(default=False)
    # Cuántas fotos se fusionaron para producir este resultado (multi-captura).
    cantidad_imagenes: Mapped[int] = mapped_column(SmallInteger, default=1)
    texto_ocr: Mapped[str | None] = mapped_column(Text, nullable=True)

    reportado_en: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reporte_campo: Mapped[str | None] = mapped_column(String(10), nullable=True)

    usuario: Mapped["Usuario"] = relationship(back_populates="escaneos")
    campos: Mapped[list["EscaneoCampo"]] = relationship(
        back_populates="escaneo", cascade="all, delete-orphan", lazy="selectin"
    )

    __table_args__ = (
        CheckConstraint(_en("nivel", NIVELES), name="ck_escaneo_nivel"),
        CheckConstraint(
            f"reporte_campo IS NULL OR {_en('reporte_campo', CAMPOS_REPORTE)}",
            name="ck_escaneo_reporte_campo",
        ),
        CheckConstraint(
            "(reportado_en IS NULL) = (reporte_campo IS NULL)",
            name="ck_escaneo_reporte_completo",
        ),
    )


class EscaneoCampo(Base):

    __tablename__ = "escaneo_campos"

    id: Mapped[int] = mapped_column(primary_key=True)
    escaneo_id: Mapped[int] = mapped_column(
        ForeignKey("escaneos.id", ondelete="CASCADE"), index=True
    )
    tipo: Mapped[str] = mapped_column(String(10))
    # El valor comunicado al usuario. Nulo si el campo no llegó al umbral.
    valor: Mapped[str | None] = mapped_column(String(200), nullable=True)
    confianza: Mapped[float] = mapped_column(Float)
    verificado: Mapped[bool] = mapped_column(default=True)

    escaneo: Mapped["Escaneo"] = relationship(back_populates="campos")

    __table_args__ = (
        CheckConstraint(_en("tipo", TIPOS_CAMPO), name="ck_escaneo_campo_tipo"),
        CheckConstraint(
            "confianza >= 0 AND confianza <= 1", name="ck_escaneo_campo_confianza"
        ),
        UniqueConstraint("escaneo_id", "tipo", name="uq_escaneo_campo"),
    )


class EnlaceEmail(Base):
    # Enlaces de un solo uso que van por mail. Se guarda solo el hash del token.

    __tablename__ = "enlaces_email"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(
        ForeignKey("usuarios.id", ondelete="CASCADE"), index=True
    )
    tipo: Mapped[str] = mapped_column(String(12))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    expira_en: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    usado_en: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    usuario: Mapped["Usuario"] = relationship(back_populates="enlaces")

    __table_args__ = (
        CheckConstraint(_en("tipo", TIPOS_ENLACE), name="ck_enlace_tipo"),
    )


# La consulta dominante del historial: "lo mío, del más reciente al más viejo".
Index("ix_escaneos_usuario_fecha", Escaneo.usuario_id, Escaneo.fecha.desc())
