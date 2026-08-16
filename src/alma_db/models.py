# Modelos ORM de la base de datos de ALMA (PostgreSQL).
#
# El esquema tiene dos mitades con reglas distintas:
#
#   * CATÁLOGO (medicamentos): el registro oficial derivado del Vademécum
#     Nacional y de PAMI. Se carga por lote y crece mes a mes; nunca se borra ni
#     se edita desde la aplicación.
#   * DATOS DE USUARIO (usuarios, preferencias, escaneos, escaneo_campos,
#     guardados): los genera la app y son borrables por el usuario.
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
    Integer,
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
# con CHECK, sumar un campo nuevo (por ejemplo el laboratorio) es una migración
# trivial y visible en el diff.
TIPOS_CAMPO = ("marca", "droga", "dosis")
NIVELES = ("completo", "parcial", "insuficiente")


def _en(columna: str, valores: tuple[str, ...]) -> str:
    return f"{columna} IN (" + ", ".join(f"'{v}'" for v in valores) + ")"


# --- Catálogo oficial de medicamentos ---

class Medicamento(Base):
    # Registro oficial (Vademécum Nacional 2018 + PAMI). Tabla de referencia:
    # de solo lectura para la aplicación, poblada por alma_db.cargar_maestro.

    __tablename__ = "medicamentos"

    id: Mapped[int] = mapped_column(primary_key=True)
    nombre_comercial: Mapped[str] = mapped_column(String(120))
    principio_activo: Mapped[str] = mapped_column(String(200))
    # Nula cuando el registro no informa concentración (1.741 de 5.946 filas).
    dosis: Mapped[str | None] = mapped_column(String(60), nullable=True)
    forma: Mapped[str | None] = mapped_column(String(80), nullable=True)
    presentacion: Mapped[str | None] = mapped_column(String(120), nullable=True)
    laboratorio: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # Qué fuentes aportaron la fila ("pami_afiliados|pami_farmacias").
    fuentes: Mapped[str | None] = mapped_column(String(80), nullable=True)
    actualizado_en: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        # Clave natural del catálogo, verificada sobre el maestro actual: las
        # 5.946 filas son únicas por esta terna. Es lo que permite que la carga
        # mensual sea idempotente (upsert por clave en vez de recrear la tabla).
        # NULLS NOT DISTINCT (PostgreSQL 15+) hace que dos filas con la misma
        # marca y droga y dosis nula cuenten como duplicadas; sin eso, el UNIQUE
        # no controlaría nada en las 1.741 filas sin dosis.
        UniqueConstraint(
            "nombre_comercial", "principio_activo", "dosis",
            name="uq_medicamento_natural",
            postgresql_nulls_not_distinct=True,
        ),
    )


# --- Datos de usuario ---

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
    # Vínculo con el catálogo cuando el resultado se pudo resolver a una fila
    # concreta. NULLABLE a propósito: hay medicamentos correctamente leídos que
    # no están en el registro (14 de 94 marcas del conjunto de evaluación), y
    # exigir la referencia dejaría fuera justamente esos casos. Los valores de
    # texto se guardan siempre en escaneo_campos, con o sin vínculo.
    medicamento_id: Mapped[int | None] = mapped_column(
        ForeignKey("medicamentos.id", ondelete="SET NULL"), nullable=True
    )

    usuario: Mapped["Usuario"] = relationship(back_populates="escaneos")
    medicamento: Mapped["Medicamento | None"] = relationship()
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
    # maestro); la dosis puede quedar en False.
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
    # Conserva el texto además del vínculo al catálogo: es lo que el usuario
    # eligió guardar y debe seguir siendo legible aunque el registro cambie.

    __tablename__ = "guardados"

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(
        ForeignKey("usuarios.id", ondelete="CASCADE"), index=True
    )
    medicamento_id: Mapped[int | None] = mapped_column(
        ForeignKey("medicamentos.id", ondelete="SET NULL"), nullable=True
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
    medicamento: Mapped["Medicamento | None"] = relationship()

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


# Índices declarados fuera de las clases: dentro de __table_args__ los atributos
# todavía no son expresiones SQL utilizables (ni para funciones ni para ordenar).

# Búsquedas del catálogo sin distinguir mayúsculas: el pipeline devuelve la marca
# en mayúsculas ("IBUPIRAC") y la droga en minúsculas ("ibuprofeno"), mientras que
# el maestro las guarda como vienen del registro.
Index("ix_medicamentos_marca_lower", func.lower(Medicamento.nombre_comercial))
Index("ix_medicamentos_droga_lower", func.lower(Medicamento.principio_activo))

# El registro guarda la marca con la presentación pegada ("IBUPIRAC 600 MG") y el
# pipeline devuelve el núcleo ("IBUPIRAC"), así que la búsqueda que más se usa es
# por la primera palabra (ver alma_db.escaneos.resolver_medicamento).
Index(
    "ix_medicamentos_marca_nucleo",
    func.split_part(func.lower(Medicamento.nombre_comercial), " ", 1),
)

# La consulta dominante del historial: "lo mío, del más reciente al más viejo".
Index("ix_escaneos_usuario_fecha", Escaneo.usuario_id, Escaneo.fecha.desc())
