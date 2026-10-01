# Verificación de la configuración de producción.
#
# En producción la API no puede arrancar con valores de desarrollo; en
# desarrollo, esos mismos valores no pueden impedir que arranque.

from __future__ import annotations

import pytest

from alma_api import configuracion, debug_log
from alma_db import auth, database

CLAVE_BUENA = "k" * 48
URL_BUENA = "postgresql+psycopg2://alma:otra-clave@db:5432/alma"


@pytest.fixture
def produccion_correcta(monkeypatch):
    monkeypatch.setattr(configuracion, "PRODUCCION", True)
    monkeypatch.setattr(configuracion, "ORIGENES", ["https://app.alma.example"])
    monkeypatch.setattr(auth, "SECRET_KEY", CLAVE_BUENA)
    monkeypatch.setattr(database, "DATABASE_URL", URL_BUENA)
    monkeypatch.setattr(debug_log, "ACTIVO", False)


def test_produccion_bien_configurada_arranca(produccion_correcta):
    assert configuracion.problemas_de_produccion() == []
    configuracion.verificar()  # no levanta excepción


@pytest.mark.parametrize("ajuste, palabra", [
    ((debug_log, "ACTIVO", True), "ALMA_DEBUG_LOG"),
    ((auth, "SECRET_KEY", configuracion.CLAVE_DE_DESARROLLO), "ALMA_SECRET_KEY"),
    ((auth, "SECRET_KEY", "corta"), "ALMA_SECRET_KEY"),
    ((configuracion, "ORIGENES", ["*"]), "ALMA_ORIGENES"),
    ((database, "DATABASE_URL", "postgresql+psycopg2://alma:alma@db:5432/alma"), "DATABASE_URL"),
])
def test_cada_valor_de_desarrollo_impide_arrancar(produccion_correcta, monkeypatch, ajuste, palabra):
    monkeypatch.setattr(*ajuste)
    with pytest.raises(RuntimeError, match=palabra):
        configuracion.verificar()


def test_informa_todos_los_problemas_juntos(produccion_correcta, monkeypatch):
    # Una sola corrida tiene que decir todo lo que falta, no de a uno.
    monkeypatch.setattr(debug_log, "ACTIVO", True)
    monkeypatch.setattr(configuracion, "ORIGENES", ["*"])
    with pytest.raises(RuntimeError) as e:
        configuracion.verificar()
    assert "ALMA_DEBUG_LOG" in str(e.value) and "ALMA_ORIGENES" in str(e.value)


def test_en_desarrollo_solo_avisa(monkeypatch, capsys):
    monkeypatch.setattr(configuracion, "PRODUCCION", False)
    monkeypatch.setattr(configuracion, "ORIGENES", ["*"])
    configuracion.verificar()  # no levanta excepción
    assert "ajuste(s) pendiente(s)" in capsys.readouterr().out


def test_la_clave_de_desarrollo_es_la_de_auth():
    # Si alguien cambia el default de auth.py sin tocar configuracion.py, el
    # control dejaría de detectarlo.
    import importlib
    import os

    assert "ALMA_SECRET_KEY" in os.environ  # los tests la fijan en conftest
    fuente = importlib.util.find_spec("alma_db.auth").origin
    with open(fuente, encoding="utf-8") as f:
        assert f'"{configuracion.CLAVE_DE_DESARROLLO}"' in f.read()
