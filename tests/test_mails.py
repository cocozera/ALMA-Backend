from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text


def _token(mail: dict) -> str:
    return re.search(r"token=([\w-]+)", mail["text"]).group(1)


def _perfil(cliente, headers) -> dict:
    r = cliente.get("/usuario/perfil", headers=headers)
    assert r.status_code == 200
    return r.json()


class TestConfirmacion:
    def test_el_registro_manda_el_mail_y_la_cuenta_funciona_sin_confirmar(
        self, cliente_db, registrar, buzon
    ):
        headers = registrar()
        assert len(buzon) == 1
        assert buzon[0]["to"] == ["ana@example.com"]
        assert "/cuenta/confirmar?token=" in buzon[0]["text"]
        assert _perfil(cliente_db, headers)["email_confirmado"] is False

    def test_el_enlace_confirma_una_sola_vez(self, cliente_db, registrar, buzon):
        headers = registrar()
        token = _token(buzon[0])
        r = cliente_db.get(f"/cuenta/confirmar?token={token}")
        assert r.status_code == 200
        assert "quedó confirmado" in r.text
        assert _perfil(cliente_db, headers)["email_confirmado"] is True
        assert cliente_db.get(f"/cuenta/confirmar?token={token}").status_code == 410

    def test_token_inventado(self, cliente_db, registrar, buzon):
        registrar()
        assert cliente_db.get("/cuenta/confirmar?token=inventado").status_code == 410
        assert cliente_db.get("/cuenta/confirmar").status_code == 410

    def test_reenviar_no_anula_el_mail_anterior(self, cliente_db, registrar, buzon):
        headers = registrar()
        viejo = _token(buzon[0])
        assert cliente_db.post("/usuario/confirmacion", headers=headers).status_code == 204
        assert cliente_db.post("/auth/confirmar", json={"token": viejo}).status_code == 204
        assert _perfil(cliente_db, headers)["email_confirmado"] is True

    def test_pedir_otra_contrasena_anula_el_enlace_anterior(self, cliente_db, registrar, buzon):
        registrar()
        cliente_db.post("/auth/olvide", json={"email": "ana@example.com"})
        viejo = _token(buzon[-1])
        cliente_db.post("/auth/olvide", json={"email": "ana@example.com"})
        assert cliente_db.post("/auth/contrasena/vigente",
                               json={"token": viejo}).status_code == 410

    def test_ya_confirmado_no_manda_otro(self, cliente_db, registrar, buzon):
        headers = registrar()
        cliente_db.get(f"/cuenta/confirmar?token={_token(buzon[0])}")
        assert cliente_db.post("/usuario/confirmacion", headers=headers).status_code == 204
        assert len(buzon) == 1

    def test_reenvio_limitado(self, cliente_db, registrar, buzon):
        headers = registrar()
        codigos = [cliente_db.post("/usuario/confirmacion", headers=headers).status_code
                   for _ in range(4)]
        assert codigos == [204, 204, 204, 429]

    def test_reenviar_exige_sesion(self, cliente_db):
        assert cliente_db.post("/usuario/confirmacion").status_code == 401


class TestContrasena:
    def _pedir(self, cliente, buzon, email="ana@example.com") -> str:
        assert cliente.post("/auth/olvide", json={"email": email}).status_code == 204
        return _token(buzon[-1])

    def test_cambio_completo(self, cliente_db, registrar, buzon):
        headers = registrar()
        token = self._pedir(cliente_db, buzon, "ANA@example.com")
        assert buzon[-1]["subject"] == "Cambiar tu contraseña de ALMA"
        formulario = cliente_db.get(f"/cuenta/contrasena?token={token}")
        assert formulario.status_code == 200
        assert 'autocomplete="new-password"' in formulario.text
        assert 'lang="es"' in formulario.text
        r = cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "nueva456"})
        assert r.status_code == 200
        assert "tu contraseña cambió" in r.text
        login = lambda p: cliente_db.post(
            "/auth/login", json={"email": "ana@example.com", "password": p}).status_code
        assert login("secreta123") == 401
        assert login("nueva456") == 200
        assert cliente_db.get("/usuario/perfil", headers=headers).status_code == 401
        nuevo = cliente_db.post(
            "/auth/login", json={"email": "ana@example.com", "password": "nueva456"})
        perfil = _perfil(cliente_db, {"Authorization": f"Bearer {nuevo.json()['access_token']}"})
        assert perfil["email_confirmado"] is True

    def test_el_enlace_sirve_una_sola_vez(self, cliente_db, registrar, buzon):
        registrar()
        token = self._pedir(cliente_db, buzon)
        cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "nueva456"})
        r = cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "otra7890"})
        assert r.status_code == 410
        assert cliente_db.get(f"/cuenta/contrasena?token={token}").status_code == 410

    def test_vence_a_los_10_minutos(self, cliente_db, registrar, buzon, db_engine):
        registrar()
        token = self._pedir(cliente_db, buzon)
        with db_engine.begin() as con:
            con.execute(text("UPDATE enlaces_email SET expira_en = :t"),
                        {"t": datetime.now(timezone.utc) - timedelta(seconds=1)})
        assert cliente_db.get(f"/cuenta/contrasena?token={token}").status_code == 410

    def test_contrasena_corta_vuelve_al_formulario(self, cliente_db, registrar, buzon):
        registrar()
        token = self._pedir(cliente_db, buzon)
        r = cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "123"})
        assert r.status_code == 422
        assert 'role="alert"' in r.text
        r = cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "á" * 40})
        assert r.status_code == 422
        r = cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "nueva456"})
        assert r.status_code == 200

    def test_email_desconocido_responde_igual_y_no_manda_nada(self, cliente_db, buzon):
        r = cliente_db.post("/auth/olvide", json={"email": "nadie@example.com"})
        assert r.status_code == 204
        assert buzon == []

    def test_pedidos_limitados_por_email(self, cliente_db, registrar, buzon):
        registrar()
        codigos = [cliente_db.post("/auth/olvide", json={"email": "ana@example.com"}).status_code
                   for _ in range(4)]
        assert codigos == [204, 204, 204, 429]

    def test_dura_10_minutos_y_al_usarse_se_borra(self, cliente_db, registrar, buzon, db_engine):
        registrar()
        self._pedir(cliente_db, buzon)
        with db_engine.connect() as con:
            dura = con.execute(text(
                "SELECT expira_en - creado_en FROM enlaces_email WHERE tipo = 'contrasena'"
            )).scalar_one()
        assert timedelta(minutes=9) < dura <= timedelta(minutes=10, seconds=5)
        token = _token(buzon[-1])
        cliente_db.post("/cuenta/contrasena", data={"token": token, "password": "nueva456"})
        with db_engine.connect() as con:
            assert con.execute(text(
                "SELECT count(*) FROM enlaces_email WHERE tipo = 'contrasena'")).scalar_one() == 0

    def test_confirmar_borra_todos_los_enlaces_de_confirmar(
        self, cliente_db, registrar, buzon, db_engine
    ):
        headers = registrar()
        cliente_db.post("/usuario/confirmacion", headers=headers)
        cliente_db.post("/auth/confirmar", json={"token": _token(buzon[0])})
        with db_engine.connect() as con:
            assert con.execute(text("SELECT count(*) FROM enlaces_email")).scalar_one() == 0
        assert cliente_db.post("/auth/confirmar",
                               json={"token": _token(buzon[1])}).status_code == 410

    def test_el_token_no_se_guarda_en_claro(self, cliente_db, registrar, buzon, db_engine):
        registrar()
        token = self._pedir(cliente_db, buzon)
        with db_engine.connect() as con:
            hashes = con.execute(text("SELECT token_hash FROM enlaces_email")).scalars().all()
        assert token not in hashes

    def test_contrasena_de_mas_de_72_bytes_en_el_registro(self, cliente_db):
        r = cliente_db.post("/auth/registro", json={
            "email": "largo@example.com", "password": "ñ" * 40,
            "nombre": "Ana", "apellido": "Pérez",
        })
        assert r.status_code == 422


class TestSinClave:
    def test_sin_clave_no_se_cae_el_registro(self, cliente_db, registrar, monkeypatch):
        from alma_api import correo

        monkeypatch.setattr(correo, "CLAVE", "")
        registrar()

    @pytest.mark.parametrize("ruta", ["/cuenta/confirmar", "/cuenta/contrasena"])
    def test_paginas_sin_base(self, cliente, ruta):
        assert cliente.get(f"{ruta}?token=x").status_code == 503


class TestDesdeLaApp:
    def test_confirmar_por_la_api(self, cliente_db, registrar, buzon):
        headers = registrar()
        token = _token(buzon[0])
        assert cliente_db.post("/auth/confirmar", json={"token": token}).status_code == 204
        assert _perfil(cliente_db, headers)["email_confirmado"] is True
        r = cliente_db.post("/auth/confirmar", json={"token": token})
        assert r.status_code == 410
        assert "ya no sirve" in r.json()["detail"]

    def test_cambiar_contrasena_por_la_api(self, cliente_db, registrar, buzon):
        registrar()
        cliente_db.post("/auth/olvide", json={"email": "ana@example.com"})
        token = _token(buzon[-1])
        vigente = cliente_db.post("/auth/contrasena/vigente", json={"token": token})
        assert vigente.status_code == 200
        assert vigente.json() == {"email": "ana@example.com"}
        corta = cliente_db.post("/auth/contrasena", json={"token": token, "password": "123"})
        assert corta.status_code == 422
        larga = cliente_db.post("/auth/contrasena", json={"token": token, "password": "ñ" * 40})
        assert larga.status_code == 422
        r = cliente_db.post("/auth/contrasena", json={"token": token, "password": "nueva456"})
        assert r.status_code == 204
        login = cliente_db.post("/auth/login",
                                json={"email": "ana@example.com", "password": "nueva456"})
        assert login.status_code == 200
        assert cliente_db.post("/auth/contrasena/vigente",
                               json={"token": token}).status_code == 410
        r = cliente_db.post("/auth/contrasena", json={"token": token, "password": "otra7890"})
        assert r.status_code == 410

    def test_un_token_de_confirmar_no_cambia_la_contrasena(self, cliente_db, registrar, buzon):
        registrar()
        token = _token(buzon[0])
        r = cliente_db.post("/auth/contrasena", json={"token": token, "password": "nueva456"})
        assert r.status_code == 410

    def test_assetlinks_para_android(self, cliente):
        r = cliente.get("/.well-known/assetlinks.json")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        destino = r.json()[0]["target"]
        assert destino["package_name"] == "ar.uade.alma.alma_frontend"
        assert all(len(h.split(":")) == 32 for h in destino["sha256_cert_fingerprints"])


def test_los_tokens_no_quedan_en_los_logs():
    import logging

    from alma_api import registro

    registro.configurar()
    filtro = next(f for f in logging.getLogger("uvicorn.access").filters
                  if isinstance(f, registro._SinTokens))
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                               ("1.2.3.4:5", "GET", "/cuenta/contrasena?token=secreto&x=1",
                                "1.1", 200), None)
    filtro.filter(record)
    assert "secreto" not in record.getMessage()
    assert "token=oculto&x=1" in record.getMessage()


class TestSesion:
    def test_renovar_da_un_token_nuevo_que_sirve(self, cliente_db, registrar):
        headers = registrar()
        r = cliente_db.post("/auth/renovar", headers=headers)
        assert r.status_code == 200
        nuevo = {"Authorization": f"Bearer {r.json()['access_token']}"}
        assert cliente_db.get("/usuario/perfil", headers=nuevo).status_code == 200

    def test_renovar_exige_sesion(self, cliente_db):
        assert cliente_db.post("/auth/renovar").status_code == 401

    def test_cambiar_la_contrasena_cierra_las_sesiones(self, cliente_db, registrar, buzon):
        headers = registrar()
        cliente_db.post("/auth/olvide", json={"email": "ana@example.com"})
        token = _token(buzon[-1])
        cliente_db.post("/auth/contrasena", json={"token": token, "password": "nueva456"})
        assert cliente_db.get("/usuario/perfil", headers=headers).status_code == 401
        login = cliente_db.post("/auth/login",
                                json={"email": "ana@example.com", "password": "nueva456"})
        nuevo = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert cliente_db.get("/usuario/perfil", headers=nuevo).status_code == 200

    def test_los_tokens_viejos_sin_fecha_siguen_sirviendo(self, cliente_db, registrar):
        from datetime import datetime, timedelta, timezone

        import jwt

        from alma_db.auth import ALGORITHM, SECRET_KEY

        registrar()
        viejo = jwt.encode({"sub": "1", "exp": datetime.now(timezone.utc) + timedelta(days=1)},
                           SECRET_KEY, algorithm=ALGORITHM)
        r = cliente_db.get("/usuario/perfil", headers={"Authorization": f"Bearer {viejo}"})
        assert r.status_code == 200
