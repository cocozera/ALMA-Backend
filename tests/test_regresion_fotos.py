# Regresión sobre las 94 fotos reales del conjunto de evaluación.
#
# Corre el pipeline sobre el texto OCR cacheado (data/cache/ocr_easy.json, el
# mismo del notebook 08) y lo compara contra data/fotos/verdad.csv, con los
# mismos criterios del notebook: marca por núcleo, droga y dosis exactas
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
import re
import unicodedata

import pytest

from alma_model.pipeline import identificar

from conftest import ROOT

# Línea base vigente (pipeline al cierre de la rama conexion-bd, umbral 0.50).
LINEA_BASE = {
    "marca": {"ok": 58, "mal": 10},
    "droga": {"ok": 56, "mal": 7},
    "dosis": {"ok": 45, "mal": 0},
}
# Dosis comunicadas en cajas cuya verdad no tiene dosis. Hoy es una sola:
# BETASONE-G-FL "95%", basura de OCR (sección 17 de la historia).
DOSIS_SIN_VERDAD_MAX = 1


def _norm(t: str) -> str:
    t = "".join(
        c for c in unicodedata.normalize("NFD", str(t).lower())
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", t.replace(",", ".")).strip()


def _coincide(valor: str, verdad: str) -> bool:
    opciones = {_norm(v) for v in verdad.split("|")}
    opciones |= {o.replace(" ", "") for o in opciones}
    return _norm(valor) in opciones or _norm(valor).replace(" ", "") in opciones


def _coincide_nucleo(valor: str, verdad: str) -> bool:
    nv = _norm(valor)
    for x in verdad.split("|"):
        nx = _norm(x)
        if nv == nx or nx.startswith(nv + " ") or nv.startswith(nx + " "):
            return True
    return _coincide(valor, verdad)


COMPARAR = {"marca": _coincide_nucleo, "droga": _coincide, "dosis": _coincide}


@pytest.fixture(scope="module")
def resultados(ocr_cache, modelos):
    with open(ROOT / "data" / "fotos" / "verdad.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    conteo = {c: {"ok": 0, "mal": 0, "sin_verdad": 0} for c in COMPARAR}
    errores: dict[str, list[str]] = {c: [] for c in COMPARAR}
    for fila in filas:
        r = identificar(ocr_cache[fila["archivo"]])
        for campo, comparar in COMPARAR.items():
            leido = getattr(r, campo)
            if leido is None or leido.valor is None:
                continue
            verdad = fila[campo]
            if not verdad:
                conteo[campo]["sin_verdad"] += 1
            elif comparar(leido.valor, verdad):
                conteo[campo]["ok"] += 1
            else:
                conteo[campo]["mal"] += 1
                errores[campo].append(f"{fila['archivo']}: '{leido.valor}' (verdad '{verdad}')")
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
