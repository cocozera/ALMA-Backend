# Conexión a la base de datos de usuarios (SQLAlchemy).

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
    # Dependencia de FastAPI: entrega una sesión y la cierra al terminar.
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def crear_tablas() -> None:
    # Crea las tablas si no existen. Importa los modelos para registrarlos.
    from alma_db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
