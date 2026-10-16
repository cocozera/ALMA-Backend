from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from alma_db import retencion

AHORA = datetime(2026, 10, 16, 12, tzinfo=timezone.utc)


def _escaneo(con, usuario_id: int, dias: int) -> None:
    con.execute(text(
        "INSERT INTO escaneos (usuario_id, fecha, nivel, confiable, cantidad_imagenes) "
        "VALUES (:u, :f, 'completo', true, 1)"
    ), {"u": usuario_id, "f": AHORA - timedelta(days=dias)})


def _enlace(con, usuario_id: int, token: str, *, usado_hace=None, vence_en: int) -> None:
    con.execute(text(
        "INSERT INTO enlaces_email (usuario_id, tipo, token_hash, expira_en, usado_en) "
        "VALUES (:u, 'contrasena', :t, :e, :usado)"
    ), {"u": usuario_id, "t": token, "e": AHORA + timedelta(days=vence_en),
        "usado": None if usado_hace is None else AHORA - timedelta(days=usado_hace)})


def _contar(con, tabla: str) -> int:
    return con.execute(text(f"SELECT count(*) FROM {tabla}")).scalar_one()


def test_borra_el_historial_de_mas_de_12_meses(registrar, db_engine):
    registrar()
    with db_engine.begin() as con:
        for dias in (10, 200, 364, 366, 800):
            _escaneo(con, 1, dias)
    with Session(db_engine) as db:
        escaneos, _ = retencion.limpiar(db, AHORA)
    assert escaneos == 2
    with db_engine.connect() as con:
        assert _contar(con, "escaneos") == 3


def test_borra_los_enlaces_vencidos_y_deja_los_que_sirven(registrar, db_engine):
    registrar()
    with db_engine.begin() as con:
        con.execute(text("DELETE FROM enlaces_email"))
        _enlace(con, 1, "a" * 64, vence_en=1)
        _enlace(con, 1, "b" * 64, vence_en=-1)
        _enlace(con, 1, "c" * 64, usado_hace=1, vence_en=1)
    with Session(db_engine) as db:
        _, enlaces = retencion.limpiar(db, AHORA)
    assert enlaces == 2
    with db_engine.connect() as con:
        quedan = con.execute(text("SELECT token_hash FROM enlaces_email ORDER BY 1")).scalars().all()
    assert quedan == ["a" * 64]


def test_la_cuenta_no_se_toca(registrar, db_engine):
    registrar()
    with db_engine.begin() as con:
        _escaneo(con, 1, 900)
    with Session(db_engine) as db:
        retencion.limpiar(db, AHORA)
    with db_engine.connect() as con:
        assert _contar(con, "usuarios") == 1
