# Criterio de acierto compartido por el test de regresión y los notebooks.

from __future__ import annotations

from alma_model.evaluacion import calificar, coincide, coincide_nucleo, resumir
from alma_model.pipeline import Campo, Identificacion


def _ident(marca=None, droga=None, dosis=None):
    campo = lambda v: Campo(v, 0.9, v or "")  # noqa: E731
    return Identificacion(campo(marca), campo(droga), campo(dosis))


def test_marca_por_nucleo():
    assert coincide_nucleo("BETNOVATE", "BETNOVATE N")
    assert coincide_nucleo("TAFIROL FORTE", "TAFIROL")
    assert not coincide_nucleo("TAFIROL", "TAFIX")


def test_droga_y_dosis_exactas_sin_tildes_ni_espacios():
    assert coincide("Paracetamol", "paracetamol")
    assert coincide("1g", "1 g")
    assert coincide("0,5 mg", "0.5 mg")
    assert not coincide("dexketoprofeno trometamina", "dexketoprofeno")


def test_alternativas_de_compuestos():
    assert coincide("fenilefrina", "prednisolona|fenilefrina")


def test_calificar():
    verdad = {"marca": "IBUPIRAC", "droga": "ibuprofeno", "dosis": ""}
    assert calificar(_ident("IBUPIRAC", None, "600 mg"), verdad) == {
        "marca": "ok", "droga": "rechazo", "dosis": "sin_verdad",
    }
    assert calificar(_ident("TAFIROL"), verdad)["marca"] == "mal"
    assert calificar(_ident(), verdad)["dosis"] == "nada"


def test_resumir():
    califs = [
        {"marca": "ok", "droga": "mal", "dosis": "nada"},
        {"marca": "rechazo", "droga": "ok", "dosis": "nada"},
    ]
    r = resumir(califs)
    assert (r["marca"]["cobertura"], r["marca"]["exactitud"]) == (0.5, 1.0)
    assert (r["droga"]["cobertura"], r["droga"]["exactitud"]) == (1.0, 0.5)
    assert r["dosis"]["cobertura"] is None and r["dosis"]["n_con_verdad"] == 0
