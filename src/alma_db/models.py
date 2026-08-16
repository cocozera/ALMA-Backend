# Modelos ORM de la base de datos de ALMA (PostgreSQL).
#
# Datos de usuario únicamente: usuarios, preferencias, escaneos, escaneo_campos
# y guardados. El catálogo oficial de medicamentos (Vademécum Nacional + PAMI)
# NO vive acá: sigue siendo un CSV leído en memoria por el pipeline de
# identificación (src/alma_model/pipeline.py), sin pasar por la base. Decisión
# de Ramiro: mantener una única fuente de verdad para el catálogo y evitar la
# complejidad de sincronizar dos copias del mismo dato.
#
# PRIVACIDAD (Ley 25.326, dato de salud sensible): no existe ninguna columna
# para la imagen ni para el texto OCR crudo. Es una decisión estructural, no una
# convención: aunque alguien quisiera guardarlos, no hay dónde. Lo único que se
# persiste de un escaneo es el resultado estructurado.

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

# Los conjuntos cerrados se modelan con CHECK sobre texto en vez de con tipos
# ENUM nativos. Un ENUM de PostgreSQL es más estricto, pero agregar un valor
# exige ALTER TYPE y el autogenerate de Alembic no detecta bien esos cambios;
# con CHECK, sumar un valor nuevo es una migración trivial y visible en el diff.
TIPOS_CAMPO = ("marca", "droga", "dosis")
NIVELES = ("completo", "parcial", "insuficiente")


def _en(columna: str, valores: tuple[str, ...]) -> str:
    return f"{columna} IN (" + ", ".join(f"'{v}'" for v in valores) + ")"


class Usuario(Base):
    __tablename__ = "usuarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Siempre en minúsculas: sin esto, "A@x.com" y "a@x.com" serían dos cuentas
    # distintas para el UNIQUE. La normalización la hace el esquema Pydantic y
    # el CHECK la garantiza aunque se inserte por fuera de la API.
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    nombre: Mapped[str] = mapped_column(String(120))
    apellido: Mapped[str] = mapped_column(String(120))
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    preferencias: Mapped["Preferencias"] = relationship(
        back_populates="usuario", uselist=False, cascade="all, delete-orphan"
    )
    escaneos: Mapped[list["Escaneo"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )
    guardados: Mapped[list["Guardado"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint("email = lower(email)", name="ck_usuario_email_minuscula"),
    )


class Preferencias(Base):
    # Ajustes de accesibilidad del usuario (voz, texto). Relación 1:1, así que la
    # clave primaria es directamente el usuario: no hace falta un id propio.

    __tablename__ = "preferencias"

    usuario_id: Mapped[int] = mapped_column(
        ForeignKey("usuarios.id", ondelete="CASCADE"), primary_key=True
    )
    velocidad_voz: Mapped[float] = mapped_column(Float, default=1.0)
    idioma: Mapped[str] = mapped_column(String(10), default="es-AR")
    tamano_texto: Mapped[str] = mapped_column(String(20), default="normal")

    usuario: Mapped["Usuario"] = relationship(back_populates="preferencias")


class Escaneo(Base):
    # Una identificación realizada por el usuario. Reemplaza a la antigua tabla
    # "historial", que aplastaba el resultado en tres columnas de texto y un
    # booleano: se perdían la confianza de cada campo y su verificación contra
    # el registro. El detalle por campo vive en escaneo_campos.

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
    # Certeza de lo leído. Eje ortogonal a "nivel": se puede tener los tres
    # campos con la dosis sin verificar contra el registro.
    confiable: Mapped[bool] = mapped_column(default=False)
    # Cuántas fotos se fusionaron para producir este resultado (multi-captura).
    cantidad_imagenes: Mapped[int] = mapped_column(SmallInteger, default=1)

    usuario: Mapped["Usuario"] = relationship(back_populates="escaneos")
    campos: Mapped[list["EscaneoCampo"]] = relationship(
        back_populates="escaneo", cascade="all, delete-orphan", lazy="selectin"
    )

    __table_args__ = (
        CheckConstraint(_en("nivel", NIVELES), name="ck_escaneo_nivel"),
    )


class EscaneoCampo(Base):
    # Un campo extraído en un escaneo, con su trazabilidad. Modelarlo como filas
    # y no como nueve columnas de "escaneos" permite sumar campos nuevos sin
    # tocar el esquema y consultar métricas por campo de forma directa.
    #
    # NO guarda el texto OCR crudo: es dato de salud sensible (ver cabecera).

    __tablename__ = "escaneo_campos"

    id: Mapped[int] = mapped_column(primary_key=True)
    escaneo_id: Mapped[int] = mapped_column(
        ForeignKey("escaneos.id", ondelete="CASCADE"), index=True
    )
    tipo: Mapped[str] = mapped_column(String(10))
    # El valor comunicado al usuario. Nulo si el campo no llegó al umbral.
    valor: Mapped[str | None] = mapped_column(String(200), nullable=True)
    confianza: Mapped[float] = mapped_column(Float)
    # ¿Se pudo contrastar contra el registro oficial? La marca y la droga lo
    # están siempre por construcción (el clasificador solo emite palabras del
    # maestro); la dosis puede quedar en False. La verificación se hace contra
    # el CSV en memoria durante la identificación, no contra la base.
    verificado: Mapped[bool] = mapped_column(default=True)

    escaneo: Mapped["Escaneo"] = relationship(back_populates="campos")

    __table_args__ = (
        CheckConstraint(_en("tipo", TIPOS_CAMPO), name="ck_escaneo_campo_tipo"),
        CheckConstraint(
            "confianza >= 0 AND confianza <= 1", name="ck_escaneo_campo_confianza"
        ),
        UniqueConstraint("escaneo_id", "tipo", name="uq_escaneo_campo"),
    )


class Guardado(Base):
    # Medicamento que el usuario guarda para acceso rápido ("mis medicamentos").
    # Guarda el texto tal como se identificó o se ingresó a mano; no hay vínculo
    # a un catálogo relacional (ver nota de cabecera).

    __tablename__ = "guardados"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(
        ForeignKey("usuarios.id", ondelete="CASCADE"), index=True
    )
    marca: Mapped[str | None] = mapped_column(String(200), nullable=True)
    droga: Mapped[str | None] = mapped_column(String(200), nullable=True)
    dosis: Mapped[str | None] = mapped_column(String(100), nullable=True)
    alias: Mapped[str | None] = mapped_column(String(120), nullable=True)
    notas: Mapped[str | None] = mapped_column(Text, nullable=True)
    creado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    usuario: Mapped["Usuario"] = relationship(back_populates="guardados")

    __table_args__ = (
        # Sin esto el mismo medicamento se puede guardar tantas veces como se
        # toque el botón. NULLS NOT DISTINCT porque los tres campos son opcionales
        # y un guardado sin dosis debe chocar con otro sin dosis.
        UniqueConstraint(
            "usuario_id", "marca", "droga", "dosis",
            name="uq_guardado_usuario_medicamento",
            postgresql_nulls_not_distinct=True,
        ),
        CheckConstraint(
            "marca IS NOT NULL OR droga IS NOT NULL",
            name="ck_guardado_no_vacio",
        ),
    )


# Índice declarado fuera de la clase: dentro de __table_args__ los atributos
# todavía no son expresiones SQL utilizables (ni para ordenar).

# La consulta dominante del historial: "lo mío, del más reciente al más viejo".
Index("ix_escaneos_usuario_fecha", Escaneo.usuario_id, Escaneo.fecha.desc())
