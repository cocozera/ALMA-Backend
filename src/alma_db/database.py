# Conexión a la base de datos (SQLAlchemy).
#
# ALMA usa PostgreSQL como único motor, en desarrollo y en producción. Antes se
# soportaba SQLite para desarrollo, pero mantener dos motores obliga a programar
# contra el mínimo común denominador y esconde diferencias reales de
# comportamiento (tipos, restricciones, mayúsculas) hasta el despliegue.

from __future__ import annotations

import logging
import os

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

log = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://alma:alma@localhost:5432/alma"
)

if not DATABASE_URL.startswith("postgresql"):
    raise RuntimeError(
        f"ALMA requiere PostgreSQL; DATABASE_URL apunta a '{DATABASE_URL.split(':')[0]}'."
    )

# pool_pre_ping descarta conexiones muertas antes de usarlas (el contenedor de la
# base puede reiniciarse sin que la API se entere).
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    # Dependencia de FastAPI: entrega una sesión y la cierra al terminar.
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verificar_esquema() -> None:
    # El esquema lo gestiona Alembic, no create_all: solo así se pueden aplicar
    # cambios sobre una base que ya tiene datos (create_all crea tablas nuevas
    # pero nunca modifica las existentes, y lo hace en silencio).
    # Esto no migra nada; solo avisa temprano y con un mensaje claro en vez de
    # dejar que la API falle recién en el primer request.
    tablas = set(inspect(engine).get_table_names())
    if "alembic_version" not in tablas:
        raise RuntimeError(
            "La base no tiene migraciones aplicadas. Ejecutar: alembic upgrade head"
        )
    faltantes = {t for t in Base.metadata.tables} - tablas
    if faltantes:
        raise RuntimeError(
            f"Faltan tablas en la base ({', '.join(sorted(faltantes))}). "
            "Ejecutar: alembic upgrade head"
        )
    with engine.connect() as con:
        total = con.execute(text("SELECT count(*) FROM medicamentos")).scalar_one()
    if total == 0:
        # No es fatal: la API identifica igual (el pipeline lee el CSV maestro),
        # pero los escaneos no van a poder vincularse al catálogo.
        log.warning(
            "La tabla 'medicamentos' está vacía. Cargar el catálogo con: "
            "python -m alma_db.cargar_maestro"
        )
