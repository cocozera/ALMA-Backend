from __future__ import annotations

import csv

import pytest

from alma_model.evaluacion import CAMPOS, calificar
from alma_model.pipeline import identificar

from conftest import ROOT

# Umbral 0,70 con refuerzo por coherencia (oct 2026): una marca menos y tres drogas más que con 0,50.
LINEA_BASE = {
    "marca": {"ok": 58, "mal": 10},
    "droga": {"ok": 60, "mal": 5},
    "dosis": {"ok": 47, "mal": 0},
}
DOSIS_SIN_VERDAD_MAX = 1


@pytest.fixture(scope="module")
def resultados(ocr_cache, modelos):
    with open(ROOT / "data" / "fotos" / "verdad.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    conteo = {c: {"ok": 0, "mal": 0, "sin_verdad": 0} for c in CAMPOS}
    errores: dict[str, list[str]] = {c: [] for c in CAMPOS}
    for fila in filas:
        r = identificar(ocr_cache[fila["archivo"]])
        for campo, resultado in calificar(r, fila).items():
            if resultado in conteo[campo]:
                conteo[campo][resultado] += 1
            if resultado == "mal":
                errores[campo].append(
                    f"{fila['archivo']}: '{getattr(r, campo).valor}' (verdad '{fila[campo]}')"
                )
    return conteo, errores, len(filas)


def test_conjunto_completo(resultados):
    *_, n = resultados
    assert n == 94


def test_cero_dosis_incorrectas(resultados):
    conteo, errores, _ = resultados
    assert conteo["dosis"]["mal"] == 0, "Dosis incorrectas comunicadas:\n" + "\n".join(errores["dosis"])
    assert conteo["dosis"]["sin_verdad"] <= DOSIS_SIN_VERDAD_MAX


@pytest.mark.parametrize("campo", list(LINEA_BASE))
def test_sin_regresion(resultados, campo):
    conteo, errores, _ = resultados
    base = LINEA_BASE[campo]
    actual = conteo[campo]
    assert actual["ok"] >= base["ok"], (
        f"{campo}: bajaron los aciertos ({base['ok']} -> {actual['ok']})"
    )
    assert actual["mal"] <= base["mal"], (
        f"{campo}: subieron los errores ({base['mal']} -> {actual['mal']}):\n"
        + "\n".join(errores[campo])
    )
