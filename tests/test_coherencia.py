from __future__ import annotations

import pytest

import alma_model.pipeline as P
from alma_model.pipeline import Campo, Identificacion


@pytest.mark.parametrize("marca, droga, esperado", [
    ("BETNOVATE", "betametasona", True),
    ("IBUPIRAC", "ibuprofeno", True),
    ("IBUPIRAC", "paracetamol", False),       # la droga no es la de esa marca
    ("CONTROL", "ibuprofeno", False),         # palabra de la escena
    ("MARCAINVENTADA", "ibuprofeno", False),  # marca fuera del registro
])
def test_coherencia_estricta(modelos, marca, droga, esperado):
    assert P._coherencia_estricta(marca, droga) is esperado


def _falsa(por_umbral):
    def identificar(texto, umbral):
        return por_umbral(umbral)
    return identificar


def test_par_coherente_bajo_el_umbral_se_acepta(monkeypatch, modelos):
    monkeypatch.setattr(P, "_identificar", _falsa(lambda u: Identificacion(
        Campo("BETNOVATE", 0.55, "Betnovate") if u <= 0.55 else Campo(None, 0.55, "Betnovate"),
        Campo("betametasona", 0.60, "betametasona") if u <= 0.60 else Campo(None, 0.6, "x"),
        None,
    )))
    r = P.identificar("texto", 0.70)
    assert r.marca.valor == "BETNOVATE" and r.droga.valor == "betametasona"


def test_par_incoherente_no_se_acepta(monkeypatch, modelos):
    monkeypatch.setattr(P, "_identificar", _falsa(lambda u: Identificacion(
        Campo("CONTROL", 0.55, "CONTROL") if u <= 0.55 else Campo(None, 0.55, "CONTROL"),
        Campo("ibuprofeno", 0.60, "ibuprofeno") if u <= 0.60 else Campo(None, 0.6, "x"),
        None,
    )))
    r = P.identificar("texto", 0.70)
    assert r.marca.valor is None


def test_con_todo_leido_no_hace_falta_reforzar(monkeypatch, modelos):
    llamados = []

    def identificar(texto, umbral):
        llamados.append(umbral)
        return Identificacion(Campo("IBUPIRAC", 0.9, ""), Campo("ibuprofeno", 0.9, ""), None)

    monkeypatch.setattr(P, "_identificar", identificar)
    P.identificar("texto", 0.70)
    assert llamados == [0.70]

