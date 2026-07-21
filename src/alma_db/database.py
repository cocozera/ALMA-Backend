"""Conexión a la base de datos de usuarios (SQLAlchemy).

La base de datos de usuarios es un almacén relacional read-write, distinto del
catálogo de medicamentos (dataset maestro), que es read-only y se carga en
memoria. Motor de producción: PostgreSQL.

La URL se toma de la variable de entorno DATABASE_URL. Si no está definida, se
usa un archivo SQLite local para desarrollo sin infraestructura; en producción
(docker-compose) se apunta a PostgreSQL.
"""

from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./alma_dev.db")

# SQLite requiere check_same_thread=False para usarse con FastAPI (varios hilos).
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    """Dependencia de FastAPI: entrega una sesión y la cierra al terminar."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def crear_tablas() -> None:
    """Crea las tablas si no existen. Importa los modelos para registrarlos."""
    from alma_db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
