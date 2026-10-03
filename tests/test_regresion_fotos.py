# Regresión sobre las 94 fotos reales del conjunto de evaluación.
#
# Corre el pipeline sobre el texto OCR cacheado (data/cache/ocr_easy.json, el
# mismo del notebook 08) y lo compara contra data/fotos/verdad.csv, con los
# mismos criterios del notebook (alma_model/evaluacion.py): marca por núcleo, droga y dosis exactas
# (admitiendo alternativas separadas por "|").
#
# Cumple dos funciones:
#   1. Seguridad: CERO dosis incorrectas comunicadas. Es una garantía, no una
#      métrica, y no admite tolerancia.
#   2. No regresión: ningún cambio puede bajar los aciertos ni subir los
#      errores respecto de la línea base vigente. Si un cambio MEJORA, hay que
#      actualizar LINEA_BASE acá (y registrar el número nuevo en la historia).
#
# No es una evaluación: no reemplaza a los notebooks ni al holdout, y no hay que
# ajustar el pipeline mirando qué fotos fallan acá (sobreajuste). Solo avisa
# cuando algo que andaba deja de andar.

from __future__ import annotations

import csv

import pytest

from alma_model.evaluacion import CAMPOS, calificar
from alma_model.pipeline import identificar

from conftest import ROOT

# Línea base vigente (pipeline al cierre de la rama conexion-bd, umbral 0.50;
# droga 57/6 desde que se acepta "dexketoprofeno trometamina" en verdad.csv;
# 57/5 desde que las listas de exclusión valen para los dos campos: TOFLUX;
# dosis 47/0 desde la limpieza del ruido alrededor de la dosis: SINLIP, TOFLUX;
# marca 59/10 desde las marcas de núcleo corto por nombre completo: T4).
LINEA_BASE = {
    "marca": {"ok": 59, "mal": 10},
    "droga": {"ok": 57, "mal": 5},
    "dosis": {"ok": 47, "mal": 0},
}
# Dosis comunicadas en cajas cuya verdad no tiene dosis. Hoy es una sola:
# BETASONE-G-FL "95%", basura de OCR que pasa todas las reglas.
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
