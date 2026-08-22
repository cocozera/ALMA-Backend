# Modelos ORM de la base de datos de ALMA (PostgreSQL).
#
# Datos de usuario únicamente: usuarios, escaneos y escaneo_campos.
#
# El catálogo oficial de medicamentos (Vademécum Nacional + PAMI) NO vive acá:
# sigue siendo un CSV leído en memoria por el pipeline de identificación
# (src/alma_model/pipeline.py), sin pasar por la base. Decisión de Ramiro:
# mantener una única fuente de verdad para el catálogo y evitar la complejidad
# de sincronizar dos copias del mismo dato.
#
# PRIVACIDAD (Ley 25.326, dato de salud sensible): no existe ninguna columna
# para la imagen; se procesa en memoria y se descarta.
#
# El texto crudo del OCR SÍ se persiste, en escaneos.texto_ocr. Es una decisión
# tomada a conciencia y con un costo: ese texto es dato de salud y puede incluir
# el nombre impreso del paciente. Se aceptó porque sin él un reporte de error del
# usuario es un contador y no un diagnóstico: las tres fallas reales que se
# corrigieron en la prueba con la app ("Enantyum?" con el símbolo pegado, "Amg"
# por "4mg", LOSACOR sin unidad) se identificaron leyendo exactamente ese texto.
# El derecho de supresión sigue cubierto: DELETE /usuario/cuenta lo borra todo en
# cascada.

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
# Qué dato señaló el usuario como incorrecto al reportar un escaneo.
CAMPOS_REPORTE = ("marca", "droga", "dosis", "todo")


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

    escaneos: Mapped[list["Escaneo"]] = relationship(
        back_populates="usuario", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint("email = lower(email)", name="ck_usuario_email_minuscula"),
    )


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
    # Texto crudo que devolvió el OCR. Es lo que permite diagnosticar un escaneo
    # que el usuario reportó como incorrecto: sin esto solo se sabe QUE falló,
    # no POR QUÉ. Ver la advertencia de privacidad en la cabecera.
    texto_ocr: Mapped[str | None] = mapped_column(Text, nullable=True)

    # --- Reporte del usuario ("este escaneo estuvo mal") ---
    # Nulo mientras nadie reporte. La ausencia de reporte NO significa que el
    # resultado fuera correcto: es una cota inferior del error, no la tasa real.
    reportado_en: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Qué dato estuvo mal. Dirige el diagnóstico: marca y droga apuntan al CRF o
    # al clasificador de léxico; dosis, a las reglas de validación.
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
        # Las dos columnas del reporte viajan juntas: o el escaneo está
        # reportado con su motivo, o no está reportado. Un estado a medias
        # (fecha sin campo, o campo sin fecha) sería un dato imposible de leer.
        CheckConstraint(
            "(reportado_en IS NULL) = (reporte_campo IS NULL)",
            name="ck_escaneo_reporte_completo",
        ),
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


# Índice declarado fuera de la clase: dentro de __table_args__ los atributos
# todavía no son expresiones SQL utilizables (ni para ordenar).

# La consulta dominante del historial: "lo mío, del más reciente al más viejo".
Index("ix_escaneos_usuario_fecha", Escaneo.usuario_id, Escaneo.fecha.desc())
