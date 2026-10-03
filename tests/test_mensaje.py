# Estado del resultado y frase para el lector de voz.
#
# En ALMA el mensaje ES el producto: es lo que la persona escucha. Estos tests
# fijan la forma de la frase y, sobre todo, que las salvedades viajen pegadas
# al dato.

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


def test_parcial_dice_que_falta():
    r = Identificacion(_campo("IBUPIRAC"), _campo("ibuprofeno"), _campo(None),
                       alertas=["dosis"])
    assert (r.nivel, r.estado) == ("parcial", "incompleto")
    assert r.mensaje.endswith("No pude leer la dosis. Probá otra foto más cerca.")


def test_parcial_enumera_varios_faltantes():
    r = Identificacion(_campo("IBUPIRAC"), None, None, alertas=["a", "b"])
    assert "No pude leer el principio activo ni la dosis." in r.mensaje


def test_insuficiente():
    r = Identificacion(alertas=["nada"])
    assert (r.nivel, r.estado, r.comunicable) == ("insuficiente", "ilegible", False)
    assert r.mensaje.startswith("No pude leer el envase.")


def test_campo_rechazado_no_se_verbaliza():
    # Un campo con valor None (rechazado) cuenta como no leído aunque tenga
    # texto OCR: nunca puede aparecer en la frase.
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
    # SIBIONICS (sensor de glucosa) o RELPAX (ausente del registro): el texto se
    # leyó bien; decir "no pude leer" sería falso y pedir otra foto, inútil.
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
