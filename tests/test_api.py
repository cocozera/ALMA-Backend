# Contrato HTTP de la API, sin base de datos (ALMA_PERSISTIR=0).
#
# El OCR se reemplaza por uno que devuelve textos fijos (fixture ocr_falso):
# lo que se prueba acá es el contrato con la app, no la lectura de la foto.

from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("modelos")

CAMPOS_RESPUESTA = {
    "confiable", "nivel", "estado", "titulo_estado", "mensaje", "marca", "droga",
    "dosis", "alertas", "advertencias", "confianza_ocr", "texto_ocr", "escaneo_id",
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
    assert cuerpo["registro_debug"] is False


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


def test_debug_desactivado_da_404(cliente):
    assert cliente.get("/debug/escaneos").status_code == 404
