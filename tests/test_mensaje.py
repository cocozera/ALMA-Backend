from __future__ import annotations

import pytest

from alma_model.pipeline import Campo, Identificacion


def _campo(valor, verificado=True):
    return Campo(valor, 0.9, valor or "", verificado=verificado)


def test_completo_y_confiable():
    r = Identificacion(_campo("IBUPIRAC"), _campo("ibuprofeno"), _campo("600 mg"))
    assert (r.nivel, r.estado, r.confiable) == ("completo", "reconocido", True)
    assert r.titulo_estado == "Medicamento reconocido"
    assert r.mensaje == "Es IBUPIRAC, ibuprofeno 600 miligramos."


def test_completo_con_dosis_sin_verificar():
    # Los dos ejes son independientes: completo pero no confiable.
    r = Identificacion(
        _campo("TAFIROL"), _campo("paracetamol"), _campo("650 mg", verificado=False),
        advertencias=["sin confirmar"],
    )
    assert (r.nivel, r.estado, r.confiable) == ("completo", "sin_confirmar", False)
    assert "No pude confirmar la dosis en el registro oficial." in r.mensaje
    # La salvedad va DESPUÉS del dato al que se refiere.
    assert r.mensaje.index("650") < r.mensaje.index("No pude confirmar")


def test_dosis_dudosa():
    r = Identificacion(_campo("IBUPIRAC"), _campo("ibuprofeno"), _campo(None),
                       alertas=["dosis"])
    assert (r.nivel, r.estado) == ("parcial", "incompleto")
    assert r.faltantes == {"dosis": "dudoso"}
    assert r.mensaje.endswith(
        "La dosis no se leyó con claridad. Probá otra foto más cerca y con buena luz.")


def test_datos_que_no_estan_en_la_foto():
    r = Identificacion(_campo("IBUPIRAC"), None, None, alertas=["a", "b"])
    assert r.faltantes == {"droga": "no_esta", "dosis": "no_esta"}
    assert ("No encontré el principio activo ni la dosis en la foto: puede estar en "
            "otra cara de la caja. Sacá otra foto de ese lado.") in r.mensaje


def test_marca_leida_que_no_esta_en_el_registro():
    r = Identificacion(Campo(None, 0.3, "RELPAX"), _campo("eletriptan"), _campo("40 mg"),
                       alertas=["x"], lectura_clara=True)
    assert r.faltantes == {"marca": "no_registrado"}
    assert ("Leí la marca, pero no figura en el registro de medicamentos que uso, así "
            "que no la nombro para no equivocarme.") in r.mensaje
    assert r.mensaje.startswith("Es eletriptan 40 miligramos.")


def test_con_lectura_borrosa_un_rechazo_no_se_atribuye_al_registro():
    r = Identificacion(Campo(None, 0.3, "R3LP"), _campo("eletriptan"), None,
                       alertas=["x"], lectura_clara=False)
    assert r.faltantes == {"marca": "dudoso", "dosis": "no_esta"}
    assert "registro" not in r.mensaje


def test_varios_motivos_a_la_vez_en_orden():
    r = Identificacion(Campo(None, 0.3, "X"), _campo("eletriptan"), None,
                       alertas=["x"], lectura_clara=True)
    assert r.faltantes == {"marca": "no_registrado", "dosis": "no_esta"}
    assert r.mensaje.index("Leí la marca") < r.mensaje.index("No encontré la dosis")


def test_dos_nombres_fuera_del_registro():
    r = Identificacion(Campo(None, 0.3, "X"), Campo(None, 0.3, "Y"), _campo("40 mg"),
                       alertas=["x"], lectura_clara=True)
    assert r.faltantes == {"marca": "no_registrado", "droga": "no_registrado"}
    assert "Leí la marca y el principio activo" in r.mensaje
    assert "no los nombro" in r.mensaje


def test_completo_no_tiene_faltantes():
    r = Identificacion(_campo("IBUPIRAC"), _campo("ibuprofeno"), _campo("600 mg"))
    assert r.faltantes == {}


def test_insuficiente():
    r = Identificacion(alertas=["nada"])
    assert (r.nivel, r.estado, r.comunicable) == ("insuficiente", "ilegible", False)
    assert r.mensaje.startswith("No pude leer el envase: la foto salió poco clara.")


def test_campo_rechazado_no_se_verbaliza():
    r = Identificacion(_campo("IBUPIRAC"), None, Campo(None, 0.99, "3%"),
                       alertas=["x"])
    assert "3" not in r.mensaje
    assert r.nivel == "parcial"


@pytest.mark.parametrize("estado", ["reconocido", "sin_confirmar", "incompleto", "ilegible"])
def test_todo_estado_tiene_titulo(estado, monkeypatch):
    monkeypatch.setattr(Identificacion, "estado", property(lambda self: estado))
    assert Identificacion().titulo_estado


FRASE_NO_RECONOCIDO = (
    "Pude leer el envase, pero no reconozco el producto. Puede que no sea un "
    "medicamento o que no esté en el registro que uso."
)


def test_lectura_clara_sin_identificar():
    r = Identificacion(alertas=["nada"], lectura_clara=True)
    assert r.estado == "ilegible"  # el contrato con la app no cambia
    assert r.titulo_estado == "Producto no reconocido"
    assert r.mensaje == FRASE_NO_RECONOCIDO


def test_lectura_clara_no_cambia_un_resultado_con_datos():
    r = Identificacion(_campo("IBUPIRAC"), None, None, alertas=["x"], lectura_clara=True)
    assert r.mensaje.startswith("Es IBUPIRAC")
    assert r.titulo_estado == "Lectura incompleta"


@pytest.mark.parametrize("texto, confianza, clara", [
    ("SIBIONICS GS1", 95, True),
    ("aspen RELPAX Eletriptan 40 mg Venta bajo receta", 94, True),
    ("1 6 8 [ 1 8el 1 0 1 1 1", 56, False),   # basura real, OCR bajo
    ("1 6 8 [ 1 8el 1 0 1 1 1", 90, False),   # sin una sola palabra legible
    ("", 90, False),
    ("SIBIONICS GS1", 69, False),
])
def test_marcar_lectura_clara(texto, confianza, clara):
    from alma_model.pipeline import marcar_lectura_clara

    r = Identificacion()
    marcar_lectura_clara(r, texto, confianza)
    assert r.lectura_clara is clara


def test_datos_descartados_no_se_atribuyen_a_la_foto():
    # Encontró los tres datos pero ninguno llegó al umbral: no es una foto mala.
    r = Identificacion(Campo(None, 0.4, "IBUPIRAC"), Campo(None, 0.3, "ibuprofeno"),
                       Campo(None, 0.2, "600 mg"), alertas=["x"])
    assert r.estado == "ilegible"
    assert r.titulo_estado == "No pude confirmar el medicamento"
    assert "no pude confirmar el medicamento con seguridad" in r.mensaje
    assert "poco clara" not in r.mensaje


def test_descartados_con_lectura_clara_sugieren_el_registro():
    r = Identificacion(Campo(None, 0.4, "RELPAX"), Campo(None, 0.3, "eletriptan"), None,
                       alertas=["x"], lectura_clara=True)
    assert r.titulo_estado == "No pude confirmar el medicamento"
    assert "no esté en el registro que uso" in r.mensaje


def test_una_palabra_suelta_no_parece_medicamento():
    # Un producto que no es medicamento: una sola palabra candidata y nada de dosis.
    r = Identificacion(Campo(None, 0.4, "SIBIONICS"), None, None, alertas=["x"],
                       lectura_clara=True)
    assert r.titulo_estado == "Producto no reconocido"
    assert r.mensaje == FRASE_NO_RECONOCIDO


def test_una_dosis_candidata_basta_para_parecer_medicamento():
    r = Identificacion(None, None, Campo(None, 0.2, "600 mg"), alertas=["x"])
    assert r.titulo_estado == "No pude confirmar el medicamento"


def test_sin_ningun_candidato_es_la_foto():
    r = Identificacion(alertas=["nada"])
    assert r.titulo_estado == "No pude leer el envase"
    assert "poco clara" in r.mensaje
