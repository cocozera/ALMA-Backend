# Conexión a la base de datos (SQLAlchemy).
#
# ALMA usa PostgreSQL como único motor, en desarrollo y en producción. Antes se
# soportaba SQLite para desarrollo, pero mantener dos motores obliga a programar
# contra el mínimo común denominador y esconde diferencias reales de
# comportamiento (tipos, restricciones, mayúsculas) hasta el despliegue.

from __future__ import annotations

import os

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg2://alma:alma@localhost:5432/alma"
)

if not DATABASE_URL.startswith("postgresql"):
    raise RuntimeError(
        f"ALMA requiere PostgreSQL; DATABASE_URL apunta a '{DATABASE_URL.split(':')[0]}'."
    )

# Interruptor de persistencia. Con ALMA_PERSISTIR=0 la API funciona igual pero no
# escribe NADA en la base: sirve para probar con fotos de ensayo sin ensuciar los
# datos reales, y para levantar el backend en una máquina que no tenga PostgreSQL
# (una demostración, por ejemplo). En ese modo la identificación responde normal
# y los endpoints de cuenta contestan 503 con el motivo.
#
# Es independiente de ALMA_DEBUG_LOG: el registro de diagnóstico en disco tiene su
# propio interruptor y sigue funcionando aunque la persistencia esté apagada.
PERSISTIR = os.getenv("ALMA_PERSISTIR", "1").strip().lower() not in ("0", "false", "no")

# pool_pre_ping descarta conexiones muertas antes de usarlas (el contenedor de la
# base puede reiniciarse sin que la API se entere).
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    # Dependencia de FastAPI: entrega una sesión y la cierra al terminar.
    #
    # Sin persistencia entrega None y ni siquiera abre la conexión: los endpoints
    # que pueden trabajar sin base (identificar) siguen respondiendo, y los que la
    # necesitan usan `requiere_db` para devolver 503 en vez de romper.
    if not PERSISTIR:
        yield None
        return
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
