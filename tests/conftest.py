# Configuración compartida de los tests.
#
# Las variables de entorno se fijan ANTES de importar cualquier módulo de ALMA,
# porque database.py, auth.py y debug_log.py las leen al importarse.

from __future__ import annotations

import os

# Los tests nunca tocan la base de desarrollo: usan una base aparte, alma_test,
# que se vacía entre test y test. Se puede apuntar a otra con
# ALMA_TEST_DATABASE_URL, siempre que su nombre termine en "_test".
os.environ["DATABASE_URL"] = os.getenv(
    "ALMA_TEST_DATABASE_URL",
    "postgresql+psycopg2://alma:alma@localhost:5432/alma_test",
)
if not os.environ["DATABASE_URL"].rsplit("/", 1)[-1].endswith("_test"):
    raise RuntimeError(
        "Los tests vacían la base en cada corrida: DATABASE_URL tiene que "
        "apuntar a una base cuyo nombre termine en '_test'."
    )
# El registro de diagnóstico guarda texto OCR en disco: los tests no deben
# escribir ahí aunque la terminal lo tenga activado.
os.environ["ALMA_DEBUG_LOG"] = "0"
os.environ.setdefault("ALMA_SECRET_KEY", "clave-de-tests-de-al-menos-32-bytes")

from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# --- Pipeline ---

@pytest.fixture(scope="session")
def modelos():
    # Carga el CRF, el clasificador y los índices del maestro una sola vez.
    from alma_model.pipeline import _modelos

    return _modelos()


@pytest.fixture(scope="session")
def ocr_cache():
    # Texto OCR real (EasyOCR) de las 94 fotos del conjunto de evaluación, el
    # mismo caché que usa el notebook 08. Permite probar el pipeline sobre
    # lecturas reales sin correr el OCR.
    import json

    with open(ROOT / "data" / "cache" / "ocr_easy.json", encoding="utf-8") as f:
        return {k: v["texto"] for k, v in json.load(f).items()}


# --- API ---

@pytest.fixture
def ocr_falso(monkeypatch):
    # Reemplaza el OCR de la API por uno que devuelve textos fijados por el
    # test, en orden. Así se prueba el contrato HTTP sin cargar EasyOCR (lento y
    # dependiente de la foto) y con resultados reproducibles.
    from alma_api import main
    from alma_model.pipeline import identificar

    textos: list[str] = []

    def _falso(arr, umbral, preprocesar):
        texto = textos.pop(0) if textos else ""
        return identificar(texto, umbral), texto, 90.0

    monkeypatch.setattr(main, "identificar_desde_array", _falso)
    return textos


@pytest.fixture(scope="session")
def png() -> bytes:
    # Una imagen válida cualquiera: con el OCR reemplazado, su contenido no importa.
    ok, buf = cv2.imencode(".png", np.full((20, 20, 3), 255, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def sin_persistencia(monkeypatch):
    from alma_db import database

    monkeypatch.setattr(database, "PERSISTIR", False)


@pytest.fixture
def cliente(sin_persistencia):
    # Cliente sin base: lo que tiene que funcionar aunque PostgreSQL no esté.
    from fastapi.testclient import TestClient

    from alma_api.main import app

    with TestClient(app) as c:
        yield c


# --- Base de datos ---

@pytest.fixture(scope="session")
def _base_migrada():
    # Lleva alma_test al esquema vigente con las migraciones reales de Alembic,
    # no con create_all: así los tests también verifican que las migraciones
    # producen el esquema que espera el código.
    from sqlalchemy.exc import OperationalError

    from alma_db.database import engine

    try:
        with engine.connect():
            pass
    except OperationalError as e:
        pytest.skip(f"PostgreSQL no disponible para tests ({e.orig}).")

    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(cfg, "head")
    return engine


@pytest.fixture
def db_engine(_base_migrada):
    from sqlalchemy import text

    yield _base_migrada
    with _base_migrada.begin() as con:
        con.execute(text("TRUNCATE usuarios RESTART IDENTITY CASCADE"))


@pytest.fixture
def cliente_db(db_engine):
    from fastapi.testclient import TestClient

    from alma_api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def registrar(cliente_db):
    # Crea una cuenta y devuelve los headers con su token.
    def _registrar(email="ana@example.com", password="secreta123"):
        r = cliente_db.post("/auth/registro", json={
            "email": email, "password": password,
            "nombre": "Ana", "apellido": "Pérez",
        })
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return _registrar
