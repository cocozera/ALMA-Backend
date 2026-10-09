from __future__ import annotations

import pytest
from sqlalchemy import inspect, text

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("modelos")]

IBUPIRAC = "IBUPIRAC Ibuprofeno 600 mg 10 Cápsulas Blandas"


def _identificar(cliente, png, headers=None):
    r = cliente.post(
        "/identificar", files={"imagen": ("a.png", png, "image/png")}, headers=headers or {}
    )
    assert r.status_code == 200, r.text
    return r.json()


def _contar(engine, tabla: str) -> int:
    with engine.connect() as con:
        return con.execute(text(f"SELECT count(*) FROM {tabla}")).scalar()


# --- Cuentas ---

class TestCuentas:
    def test_registro_y_perfil(self, cliente_db, registrar):
        headers = registrar()
        r = cliente_db.get("/usuario/perfil", headers=headers)
        assert r.status_code == 200
        assert r.json()["email"] == "ana@example.com"
        assert "password_hash" not in r.json()

    def test_email_sin_distincion_de_mayusculas(self, cliente_db, registrar):
        registrar("Ana@Example.com")
        r = cliente_db.post("/auth/login", json={
            "email": "ANA@EXAMPLE.COM", "password": "secreta123",
        })
        assert r.status_code == 200
        r = cliente_db.post("/auth/registro", json={
            "email": "ana@example.com", "password": "otra1234",
            "nombre": "X", "apellido": "Y",
        })
        assert r.status_code == 409

    def test_login_incorrecto(self, cliente_db, registrar):
        registrar()
        r = cliente_db.post("/auth/login", json={
            "email": "ana@example.com", "password": "equivocada",
        })
        assert r.status_code == 401

    @pytest.mark.parametrize("cambio", [
        {"password": "corta"},
        {"nombre": "   "},
        {"apellido": ""},
        {"email": "no-es-email"},
    ])
    def test_registro_valida_los_datos(self, cliente_db, cambio):
        datos = {"email": "b@example.com", "password": "secreta123",
                 "nombre": "B", "apellido": "C"} | cambio
        assert cliente_db.post("/auth/registro", json=datos).status_code == 422

    def test_la_contrasena_no_se_guarda_en_claro(self, cliente_db, registrar, db_engine):
        registrar()
        with db_engine.connect() as con:
            hash_ = con.execute(text("SELECT password_hash FROM usuarios")).scalar()
        assert "secreta123" not in hash_ and hash_.startswith("$2")

    @pytest.mark.parametrize("headers", [
        {}, {"Authorization": "Bearer basura"},
    ])
    def test_endpoints_privados_exigen_token(self, cliente_db, headers):
        assert cliente_db.get("/usuario/escaneos", headers=headers).status_code == 401

    def test_token_de_cuenta_borrada(self, cliente_db, registrar):
        headers = registrar()
        assert cliente_db.delete("/usuario/cuenta", headers=headers).status_code == 204
        assert cliente_db.get("/usuario/perfil", headers=headers).status_code == 401


# --- Historial ---

class TestHistorial:
    def test_anonimo_no_deja_rastro(self, cliente_db, ocr_falso, png, db_engine):
        ocr_falso.append(IBUPIRAC)
        assert _identificar(cliente_db, png)["escaneo_id"] is None
        assert _contar(db_engine, "escaneos") == 0

    def test_la_respuesta_trae_el_id_del_escaneo_guardado(
        self, cliente_db, registrar, ocr_falso, png
    ):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        id_ = _identificar(cliente_db, png, headers)["escaneo_id"]
        [escaneo] = cliente_db.get("/usuario/escaneos", headers=headers).json()
        assert id_ == escaneo["id"]
        r = cliente_db.post(f"/usuario/escaneos/{id_}/reporte", headers=headers,
                            json={"campo": "dosis"})
        assert r.status_code == 204

    def test_con_token_se_guarda_con_detalle_por_campo(
        self, cliente_db, registrar, ocr_falso, png
    ):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        [escaneo] = cliente_db.get("/usuario/escaneos", headers=headers).json()
        assert (escaneo["marca"], escaneo["droga"], escaneo["dosis"]) == (
            "IBUPIRAC", "ibuprofeno", "600 mg"
        )
        assert escaneo["nivel"] == "completo" and escaneo["confiable"] is True
        assert {c["tipo"] for c in escaneo["campos"]} == {"marca", "droga", "dosis"}
        assert escaneo["texto_ocr"] is None  # el texto OCR no se guarda
        assert escaneo["reportado_en"] is None

    def test_multicaptura_guarda_la_cantidad(self, cliente_db, registrar, ocr_falso, png):
        headers = registrar()
        ocr_falso.extend([IBUPIRAC, IBUPIRAC])
        cliente_db.post("/identificar", headers=headers, files=[
            ("imagen", ("a.png", png, "image/png")),
            ("imagen", ("b.png", png, "image/png")),
        ])
        [escaneo] = cliente_db.get("/usuario/escaneos", headers=headers).json()
        assert escaneo["cantidad_imagenes"] == 2

    def test_orden_del_mas_reciente_y_limite(self, cliente_db, registrar, ocr_falso, png):
        headers = registrar()
        ocr_falso.extend([IBUPIRAC, "", "TAFIROL Paracetamol 500 mg comprimidos"])
        for _ in range(3):
            _identificar(cliente_db, png, headers)
        escaneos = cliente_db.get("/usuario/escaneos", headers=headers).json()
        assert [e["marca"] for e in escaneos] == ["TAFIROL", None, "IBUPIRAC"]
        r = cliente_db.get("/usuario/escaneos", headers=headers, params={"limite": 1})
        assert len(r.json()) == 1

    def test_aislamiento_entre_usuarios(self, cliente_db, registrar, ocr_falso, png):
        ana = registrar("ana@example.com")
        beto = registrar("beto@example.com")
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, ana)
        [escaneo] = cliente_db.get("/usuario/escaneos", headers=ana).json()

        assert cliente_db.get("/usuario/escaneos", headers=beto).json() == []
        id_ = escaneo["id"]
        assert cliente_db.post(f"/usuario/escaneos/{id_}/reporte", headers=beto,
                               json={"campo": "marca"}).status_code == 404
        assert cliente_db.delete(f"/usuario/escaneos/{id_}/reporte",
                                 headers=beto).status_code == 404
        assert cliente_db.delete(f"/usuario/escaneos/{id_}", headers=beto).status_code == 404
        cliente_db.delete("/usuario/escaneos", headers=beto)
        assert len(cliente_db.get("/usuario/escaneos", headers=ana).json()) == 1

    def test_borrar_un_escaneo_y_vaciar(self, cliente_db, registrar, ocr_falso, png, db_engine):
        headers = registrar()
        ocr_falso.extend([IBUPIRAC, IBUPIRAC])
        _identificar(cliente_db, png, headers)
        _identificar(cliente_db, png, headers)
        primero = cliente_db.get("/usuario/escaneos", headers=headers).json()[0]["id"]
        assert cliente_db.delete(f"/usuario/escaneos/{primero}", headers=headers).status_code == 204
        assert _contar(db_engine, "escaneos") == 1
        assert cliente_db.delete("/usuario/escaneos", headers=headers).status_code == 204
        assert _contar(db_engine, "escaneos") == 0
        assert _contar(db_engine, "escaneo_campos") == 0

    def test_si_falla_el_guardado_el_resultado_llega_igual(
        self, cliente_db, registrar, ocr_falso, png, monkeypatch
    ):
        from sqlalchemy.exc import OperationalError

        from alma_api import main

        def _falla(*a, **k):
            raise OperationalError("INSERT", {}, Exception("base caída"))

        headers = registrar()
        monkeypatch.setattr(main.repo_escaneos, "registrar", _falla)
        ocr_falso.append(IBUPIRAC)
        cuerpo = _identificar(cliente_db, png, headers)
        assert cuerpo["marca"]["valor"] == "IBUPIRAC"
        assert cuerpo["escaneo_id"] is None  # no quedó guardado: nada que reportar


# --- Reportes ---

class TestReportes:
    @pytest.fixture
    def escaneo(self, cliente_db, registrar, ocr_falso, png):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        id_ = cliente_db.get("/usuario/escaneos", headers=headers).json()[0]["id"]
        return id_, headers

    def _leer(self, cliente_db, headers):
        return cliente_db.get("/usuario/escaneos", headers=headers).json()[0]

    def test_reportar_es_idempotente(self, cliente_db, escaneo):
        id_, headers = escaneo
        ruta = f"/usuario/escaneos/{id_}/reporte"
        assert cliente_db.post(ruta, headers=headers, json={"campo": "dosis"}).status_code == 204
        assert cliente_db.post(ruta, headers=headers, json={"campo": "marca"}).status_code == 204
        e = self._leer(cliente_db, headers)
        assert e["reporte_campo"] == "marca" and e["reportado_en"] is not None

    def test_deshacer(self, cliente_db, escaneo):
        id_, headers = escaneo
        ruta = f"/usuario/escaneos/{id_}/reporte"
        cliente_db.post(ruta, headers=headers, json={"campo": "todo"})
        assert cliente_db.delete(ruta, headers=headers).status_code == 204
        e = self._leer(cliente_db, headers)
        assert e["reporte_campo"] is None and e["reportado_en"] is None

    def test_solo_campos_cerrados(self, cliente_db, escaneo):
        # Sin texto libre: la persona no puede escribir datos de su medicación.
        id_, headers = escaneo
        r = cliente_db.post(f"/usuario/escaneos/{id_}/reporte", headers=headers,
                            json={"campo": "tomo esto para la presión"})
        assert r.status_code == 422

    def test_escaneo_inexistente(self, cliente_db, escaneo):
        _, headers = escaneo
        r = cliente_db.post("/usuario/escaneos/999999/reporte", headers=headers,
                            json={"campo": "marca"})
        assert r.status_code == 404


# --- Métricas (solo admin) ---

class TestMetricas:
    @pytest.fixture
    def admin(self, registrar):
        from alma_db.hacer_admin import asignar_rol

        headers = registrar("admin@example.com")
        assert asignar_rol("admin@example.com")
        return headers

    def test_sin_sesion_401_y_usuario_comun_403(self, cliente_db, registrar):
        assert cliente_db.get("/metricas").status_code == 401
        headers = registrar()
        assert cliente_db.get("/metricas", headers=headers).status_code == 403
        assert cliente_db.get("/metricas/reportes", headers=headers).status_code == 403

    def test_el_perfil_informa_el_rol(self, cliente_db, registrar, admin):
        assert cliente_db.get("/usuario/perfil", headers=registrar()).json()["rol"] == "usuario"
        assert cliente_db.get("/usuario/perfil", headers=admin).json()["rol"] == "admin"

    def test_sin_escaneos(self, cliente_db, admin):
        m = cliente_db.get("/metricas", headers=admin).json()
        assert m["total_escaneos"] == 0
        assert m["resumen"]["con_reporte"]["pct"] == 0.0

    def test_agregadas(self, cliente_db, registrar, admin, ocr_falso, png):
        headers = registrar()
        ocr_falso.extend([IBUPIRAC, IBUPIRAC, ""])
        for _ in range(3):
            _identificar(cliente_db, png, headers)
        id_ = cliente_db.get("/usuario/escaneos", headers=headers).json()[-1]["id"]
        # Un solo botón: el reporte sin campo cuenta como "todo".
        assert cliente_db.post(f"/usuario/escaneos/{id_}/reporte",
                               headers=headers).status_code == 204

        m = cliente_db.get("/metricas", headers=admin).json()
        assert m["total_escaneos"] == 3
        assert m["resumen"]["completos_sin_reporte"] == {"cantidad": 1, "pct": 33.3}
        assert m["resumen"]["con_reporte"] == {"cantidad": 1, "pct": 33.3}
        assert m["lectura"]["por_nivel"]["insuficiente"]["cantidad"] == 1
        for tipo in ("marca", "droga", "dosis"):
            assert m["por_campo"][tipo]["cobertura_pct"] == 66.7
            assert m["por_campo"][tipo]["leidos_sin_reporte"]["cantidad"] == 1
        assert m["reportes"]["por_campo"]["todo"] == 1
        assert m["marcas_mas_reportadas"] == [
            {"marca": "IBUPIRAC", "reportes": 1, "escaneos": 2, "pct": 50.0}]
        assert sum(s["escaneos"] for s in m["evolucion_semanal"]) == 3
        assert m["confianza_media"]["con_reporte"] is not None

    def test_reporte_de_un_campo_no_descuenta_los_otros(
        self, cliente_db, registrar, admin, ocr_falso, png
    ):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        id_ = cliente_db.get("/usuario/escaneos", headers=headers).json()[0]["id"]
        cliente_db.post(f"/usuario/escaneos/{id_}/reporte", headers=headers,
                        json={"campo": "dosis"})
        campos = cliente_db.get("/metricas", headers=admin).json()["por_campo"]
        assert campos["dosis"]["leidos_sin_reporte"]["cantidad"] == 0
        assert campos["marca"]["leidos_sin_reporte"]["cantidad"] == 1

    def test_listado_de_reportes_sin_datos_personales(
        self, cliente_db, registrar, admin, ocr_falso, png
    ):
        headers = registrar()
        ocr_falso.extend([IBUPIRAC, IBUPIRAC])
        _identificar(cliente_db, png, headers)
        _identificar(cliente_db, png, headers)
        id_ = cliente_db.get("/usuario/escaneos", headers=headers).json()[0]["id"]
        cliente_db.post(f"/usuario/escaneos/{id_}/reporte", headers=headers)

        lista = cliente_db.get("/metricas/reportes", headers=admin).json()
        assert [r["id"] for r in lista] == [id_]
        assert lista[0]["campos"]["marca"]["valor"] == "IBUPIRAC"
        crudo = str(lista) + str(cliente_db.get("/metricas", headers=admin).json())
        for dato in ("ana@example.com", "Ana", "Pérez", "usuario_id"):
            assert dato not in crudo

    def test_filtro_por_fechas(self, cliente_db, registrar, admin, ocr_falso, png):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        assert cliente_db.get("/metricas?desde=2000-01-01&hasta=2000-12-31",
                              headers=admin).json()["total_escaneos"] == 0
        assert cliente_db.get("/metricas?desde=2000-01-01",
                              headers=admin).json()["total_escaneos"] == 1
        assert cliente_db.get("/metricas?desde=2001-01-01&hasta=2000-01-01",
                              headers=admin).status_code == 422

    def test_campo_rechazado_no_cuenta_como_verificado(
        self, cliente_db, registrar, admin, ocr_falso, png
    ):
        headers = registrar()
        # Dosis leída pero rechazada (porcentaje en cápsulas).
        ocr_falso.append("IBUPIRAC Ibuprofeno 3% 10 Cápsulas Blandas")
        _identificar(cliente_db, png, headers)
        m = cliente_db.get("/metricas", headers=admin).json()
        assert m["por_campo"]["dosis"]["verificados_pct"] == 0.0


# --- Privacidad y esquema ---

class TestPrivacidadYEsquema:
    def test_ninguna_tabla_guarda_imagenes(self, db_engine):
        insp = inspect(db_engine)
        for tabla in insp.get_table_names():
            for col in insp.get_columns(tabla):
                assert "BYTEA" not in str(col["type"]).upper(), (tabla, col["name"])
                assert col["name"] not in ("imagen", "foto")

    def test_el_texto_ocr_no_se_guarda(
        self, cliente_db, registrar, ocr_falso, png, db_engine
    ):
        headers = registrar()
        con_nombre = IBUPIRAC + " Paciente: Juan Pérez"
        ocr_falso.extend([con_nombre, con_nombre, con_nombre])
        _identificar(cliente_db, png, headers)
        cliente_db.post("/identificar", headers=headers, files=[
            ("imagen", ("a.png", png, "image/png")),
            ("imagen", ("b.png", png, "image/png")),
        ])
        with db_engine.connect() as con:
            assert con.execute(text(
                "SELECT count(*) FROM escaneos WHERE texto_ocr IS NOT NULL"
            )).scalar() == 0
            for tabla in ("escaneos", "escaneo_campos"):
                filas = con.execute(text(f"SELECT * FROM {tabla}")).all()
                assert filas and not any("Pérez" in str(f) for f in filas)

    def test_borrar_la_cuenta_borra_todo_en_cascada(
        self, cliente_db, registrar, ocr_falso, png, db_engine
    ):
        # Derecho de supresión (Ley 25.326).
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        assert cliente_db.delete("/usuario/cuenta", headers=headers).status_code == 204
        for tabla in ("usuarios", "escaneos", "escaneo_campos"):
            assert _contar(db_engine, tabla) == 0

    def test_cascada_definida_en_la_base_y_no_solo_en_el_orm(
        self, cliente_db, registrar, ocr_falso, png, db_engine
    ):
        headers = registrar()
        ocr_falso.append(IBUPIRAC)
        _identificar(cliente_db, png, headers)
        with db_engine.begin() as con:
            con.execute(text("DELETE FROM usuarios"))
        assert _contar(db_engine, "escaneos") == 0
        assert _contar(db_engine, "escaneo_campos") == 0

    @pytest.mark.parametrize("sql", [
        "INSERT INTO usuarios (email, password_hash, nombre, apellido) "
        "VALUES ('MAYUS@example.com', 'x', 'a', 'b')",
        "INSERT INTO escaneos (usuario_id, nivel, confiable, cantidad_imagenes) "
        "VALUES (1, 'casi', false, 1)",
        "INSERT INTO escaneos (usuario_id, nivel, confiable, cantidad_imagenes, "
        "reporte_campo) VALUES (1, 'completo', false, 1, 'marca')",
    ])
    def test_restricciones_de_la_base(self, registrar, db_engine, sql):
        from sqlalchemy.exc import IntegrityError

        registrar()
        with pytest.raises(IntegrityError):
            with db_engine.begin() as con:
                con.execute(text(sql))

    def test_migraciones_al_dia_con_los_modelos(self, db_engine):
        # Si alguien cambia models.py sin generar la migración, esto lo detecta.
        from alembic.autogenerate import compare_metadata
        from alembic.migration import MigrationContext

        from alma_db.database import Base

        with db_engine.connect() as con:
            ctx = MigrationContext.configure(con, opts={
                "compare_type": True, "compare_server_default": True,
            })
            diferencias = compare_metadata(ctx, Base.metadata)
        assert diferencias == [], f"Hay cambios sin migrar: {diferencias}"
