# Combinación de varias capturas del mismo envase (multi-captura).
#
# Fusionar abre dos riesgos que no existen con una sola foto: armar un
# medicamento inexistente con datos de dos cajas distintas, y aceptar una dosis
# que se validó contra una marca que después no ganó.

from __future__ import annotations

import pytest

from alma_model.pipeline import Campo, Identificacion, fusionar, identificar

pytestmark = pytest.mark.usefixtures("modelos")

FRENTE_ENANTYUM = "Enantyum 25 mg 20 comprimidos recubiertos"
LATERAL_ENANTYUM = "Dexketoprofeno trometamol 25 mg Vía oral 20 comprimidos"
TAFIROL = "TAFIROL Paracetamol 500 mg comprimidos"


def _lecturas(*textos: str):
    return [(identificar(t), t) for t in textos]


def test_sin_lecturas():
    r = fusionar([])
    assert r.alertas and not r.comunicable


def test_una_sola_lectura_queda_igual():
    lect = _lecturas(TAFIROL)
    assert fusionar(lect) is lect[0][0]


def test_combina_frente_y_lateral():
    r = fusionar(_lecturas(FRENTE_ENANTYUM, LATERAL_ENANTYUM))
    assert r.marca.valor == "ENANTYUM"
    assert r.droga.valor is not None and "dexketoprofeno" in r.droga.valor.lower()
    assert r.dosis.valor == "25 mg"
    assert not any("envases distintos" in a for a in r.alertas)


def test_marca_y_droga_de_cajas_distintas_no_se_combinan():
    # Falla detectada al probar: TAFIROL (paracetamol) + dexketoprofeno de otra
    # caja pasaba como un medicamento coherente.
    r = fusionar(_lecturas("TAFIROL comprimidos", LATERAL_ENANTYUM))
    assert any("envases distintos" in a for a in r.alertas)
    nombres = {
        (r.marca.valor if r.marca else None),
        (r.droga.valor.lower() if r.droga and r.droga.valor else None),
    }
    assert not ({"TAFIROL"} <= nombres and any(
        n and "dexketoprofeno" in n for n in nombres
    ))


def test_dos_marcas_distintas_no_se_combinan():
    r = fusionar(_lecturas(TAFIROL, FRENTE_ENANTYUM))
    assert any("envases distintos" in a for a in r.alertas)


def test_la_dosis_se_revalida_contra_la_marca_ganadora():
    # Una dosis aceptada en su foto se vuelve a validar con la marca y la droga
    # que quedaron. Se arma a mano: una lectura con una dosis en % sobre texto de
    # cápsulas tiene que caer aunque la lectura original la haya aceptado.
    marca = Campo("IBUPIRAC", 0.9, "IBUPIRAC")
    droga = Campo("ibuprofeno", 0.9, "ibuprofeno")
    a = Identificacion(marca=marca, droga=droga)
    b = Identificacion(dosis=Campo("3%", 0.99, "3%"))
    r = fusionar([(a, "IBUPIRAC ibuprofeno"), (b, "10 Cápsulas Blandas 3%")])
    assert r.dosis.valor is None
    assert r.alertas
