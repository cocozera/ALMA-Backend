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

PERSISTIR = os.getenv("ALMA_PERSISTIR", "1").strip().lower() not in ("0", "false", "no")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    if not PERSISTIR:
        yield None
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verificar_esquema() -> None:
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
