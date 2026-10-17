from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("modelos")

CAMPOS_RESPUESTA = {
    "confiable", "nivel", "estado", "titulo_estado", "mensaje", "marca", "droga",
    "dosis", "alertas", "advertencias", "confianza_ocr", "texto_ocr", "escaneo_id",
    "faltantes",
}


def _post(cliente, png, n=1, **params):
    archivos = [("imagen", (f"caja{i}.png", png, "image/png")) for i in range(n)]
    return cliente.post("/identificar", files=archivos, params=params)


def test_salud_informa_el_modo(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["estado"] == "ok"
    assert cuerpo["persistencia"] is False
    assert "registro_debug" not in cuerpo
    assert cuerpo["version"] == "local"


def test_identificar_contrato(cliente, ocr_falso, png):
    ocr_falso.append("IBUPIRAC Ibuprofeno 600 mg 10 Cápsulas Blandas")
    r = _post(cliente, png)
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) == CAMPOS_RESPUESTA
    assert cuerpo["estado"] == "reconocido"
    assert cuerpo["marca"]["valor"] == "IBUPIRAC"
    assert cuerpo["dosis"] == {
        "valor": "600 mg", "confianza": cuerpo["dosis"]["confianza"],
        "texto_ocr": "600 mg", "verificado": True,
    }
    assert 0 <= cuerpo["dosis"]["confianza"] <= 1
    assert cuerpo["mensaje"] == "Es IBUPIRAC, ibuprofeno 600 miligramos."
    assert cuerpo["escaneo_id"] is None  # sin persistencia no hay qué reportar
    assert cuerpo["faltantes"] == {}


def test_identificar_dice_por_que_falta_un_dato(cliente, ocr_falso, png):
    ocr_falso.append("IBUPIRAC Ibuprofeno 10 Cápsulas Blandas")
    cuerpo = _post(cliente, png).json()
    assert cuerpo["faltantes"]["dosis"] == "no_esta"
    assert "No encontré" in cuerpo["mensaje"] and "otra cara de la caja" in cuerpo["mensaje"]


def test_identificar_sin_lectura(cliente, ocr_falso, png):
    ocr_falso.append("")
    cuerpo = _post(cliente, png).json()
    assert cuerpo["estado"] == "ilegible"
    assert cuerpo["marca"] is None and cuerpo["alertas"]


def test_producto_no_reconocido(cliente, ocr_falso, png, modelos):
    # El OCR falso devuelve confianza 90: texto bien leído que no es un medicamento.
    ocr_falso.append("SIBIONICS GS1")
    cuerpo = _post(cliente, png).json()
    assert cuerpo["estado"] == "ilegible"
    assert cuerpo["titulo_estado"] == "Producto no reconocido"
    assert cuerpo["mensaje"].startswith("Pude leer el envase")


def test_multicaptura(cliente, ocr_falso, png):
    ocr_falso.extend([
        "Enantyum 25 mg 20 comprimidos recubiertos",
        "Dexketoprofeno trometamol 25 mg Vía oral 20 comprimidos",
    ])
    cuerpo = _post(cliente, png, n=2).json()
    assert cuerpo["nivel"] == "completo"
    # El texto informado es el de todas las tomas, para trazabilidad.
    assert cuerpo["texto_ocr"].count("\n") == 1


def test_umbral_fuera_de_rango(cliente, png):
    assert _post(cliente, png, umbral=1.5).status_code == 422


def test_demasiadas_imagenes(cliente, png):
    assert _post(cliente, png, n=4).status_code == 413


def test_tipo_no_soportado(cliente):
    r = cliente.post("/identificar", files={"imagen": ("a.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 415


def test_imagen_vacia(cliente):
    r = cliente.post("/identificar", files={"imagen": ("a.png", b"", "image/png")})
    assert r.status_code == 400


def test_imagen_corrupta(cliente):
    r = cliente.post("/identificar", files={"imagen": ("a.png", b"no soy png", "image/png")})
    assert r.status_code == 400


def test_imagen_demasiado_grande(cliente, monkeypatch, png):
    from alma_api import main

    monkeypatch.setattr(main, "MAX_BYTES", len(png) - 1)
    assert _post(cliente, png).status_code == 413


def test_sin_imagen(cliente):
    assert cliente.post("/identificar").status_code == 422


def test_token_invalido_no_bloquea_la_identificacion(cliente, ocr_falso, png):
    # /identificar nunca exige login: un token roto se trata como anónimo.
    ocr_falso.append("IBUPIRAC Ibuprofeno 600 mg comprimidos")
    r = cliente.post(
        "/identificar",
        files={"imagen": ("a.png", png, "image/png")},
        headers={"Authorization": "Bearer basura"},
    )
    assert r.status_code == 200


@pytest.mark.parametrize("metodo, ruta", [
    ("post", "/auth/login"),
    ("get", "/usuario/perfil"),
    ("get", "/usuario/escaneos"),
    ("delete", "/usuario/cuenta"),
    ("get", "/metricas"),
])
def test_sin_persistencia_los_endpoints_de_cuenta_dan_503(cliente, metodo, ruta):
    kwargs = {"json": {"email": "a@example.com", "password": "x"}} if metodo == "post" else {}
    assert getattr(cliente, metodo)(ruta, **kwargs).status_code == 503


def test_la_ruta_de_diagnostico_ya_no_existe(cliente):
    assert cliente.get("/debug/escaneos").status_code == 404


def test_log_por_escaneo_sin_datos_sensibles(cliente, ocr_falso, png, caplog):
    import logging

    ocr_falso.append("IBUPIRAC Ibuprofeno 600 mg 10 Cápsulas Blandas")
    with caplog.at_level(logging.INFO, logger="alma"):
        r = cliente.post("/identificar", files={"imagen": ("a.png", png, "image/png")})
    assert r.status_code == 200
    lineas = [m for m in caplog.messages if m.startswith("escaneo ")]
    assert len(lineas) == 1
    assert "estado=reconocido" in lineas[0] and "leidos=marca,droga,dosis" in lineas[0]
    assert "fotos=1" in lineas[0] and "cuenta=no" in lineas[0]
    for dato in ("IBUPIRAC", "Ibuprofeno", "600"):
        assert dato not in lineas[0]


def test_un_escaneo_no_bloquea_al_resto_de_la_api(cliente, monkeypatch, png):
    import threading
    import time

    from alma_api import main
    from alma_model.pipeline import identificar

    def _lento(arr, umbral, preprocesar):
        time.sleep(1.0)
        return identificar("", umbral), "", 90.0

    monkeypatch.setattr(main, "identificar_desde_array", _lento)
    escaneo = threading.Thread(target=lambda: cliente.post(
        "/identificar", files={"imagen": ("a.png", png, "image/png")}))
    escaneo.start()
    time.sleep(0.2)
    inicio = time.perf_counter()
    assert cliente.get("/salud").status_code == 200
    assert time.perf_counter() - inicio < 0.5
    escaneo.join()
