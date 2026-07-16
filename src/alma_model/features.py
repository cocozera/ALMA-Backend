"""Extracción de features para el CRF.

Cada token se representa con features léxicas (forma, prefijos/sufijos,
patrones numéricos) y de conocimiento de dominio (gazetteers de marcas y
drogas construidos desde el dataset maestro, unidades de dosis), más el
contexto de los tokens vecinos.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GAZETTEERS = ROOT / "data" / "gazetteers"

DOSE_UNITS = {"mg", "g", "mcg", "ug", "µg", "ui", "u.i.", "ml", "%", "mg/ml", "mcg/ml"}
NUM_RE = re.compile(r"^\d+([.,]\d+)?$")
DOSE_NUM_RE = re.compile(r"^\d+([.,]\d+)?(/\d+([.,]\d+)?)*$")  # 500 | 12.5 | 50/500
HAS_DIGIT_RE = re.compile(r"\d")


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def norm(text: str) -> str:
    return strip_accents(text.lower().strip())


def load_gazetteers() -> tuple[set[str], set[str]]:
    marcas = set((GAZETTEERS / "gazetteer_marcas.txt").read_text("utf-8").splitlines())
    drogas = set((GAZETTEERS / "gazetteer_drogas.txt").read_text("utf-8").splitlines())
    return marcas, drogas


def shape(token: str) -> str:
    """Forma del token: "Tafirol" -> "Xxx", "500" -> "d", "A-12" -> "X-d"."""
    out = []
    for c in token:
        if c.isupper():
            k = "X"
        elif c.islower():
            k = "x"
        elif c.isdigit():
            k = "d"
        else:
            k = c
        if not out or out[-1] != k:
            out.append(k)
    return "".join(out)


def token_features(tokens: list[str], i: int, marcas: set[str], drogas: set[str]) -> dict:
    token = tokens[i]
    low = norm(token)
    features = {
        "bias": 1.0,
        "token.lower": low,
        "token.shape": shape(token),
        "token.isupper": token.isupper(),
        "token.istitle": token.istitle(),
        "token.isdigit": token.isdigit(),
        "token.hasdigit": bool(HAS_DIGIT_RE.search(token)),
        "token.isnum": bool(NUM_RE.match(token)),
        "token.isdosenum": bool(DOSE_NUM_RE.match(low)),
        "token.isdoseunit": low.rstrip(".") in DOSE_UNITS or low.endswith(("mg", "mcg", "%")),
        "token.in_marcas": low in marcas,
        "token.in_drogas": low in drogas,
        "token.len": min(len(token), 12),
        "prefix2": low[:2],
        "prefix3": low[:3],
        "suffix2": low[-2:],
        "suffix3": low[-3:],
    }
    for offset in (-2, -1, 1, 2):
        j = i + offset
        if 0 <= j < len(tokens):
            neighbor = tokens[j]
            nlow = norm(neighbor)
            features.update(
                {
                    f"{offset}:token.lower": nlow,
                    f"{offset}:token.shape": shape(neighbor),
                    f"{offset}:token.in_marcas": nlow in marcas,
                    f"{offset}:token.in_drogas": nlow in drogas,
                    f"{offset}:token.isdoseunit": nlow.rstrip(".") in DOSE_UNITS,
                    f"{offset}:token.isdosenum": bool(DOSE_NUM_RE.match(nlow)),
                }
            )
    if i == 0:
        features["BOS"] = True
    if i == len(tokens) - 1:
        features["EOS"] = True
    return features


def sequence_features(tokens: list[str], marcas: set[str], drogas: set[str]) -> list[dict]:
    return [token_features(tokens, i, marcas, drogas) for i in range(len(tokens))]


def filter_features(X: list[list[dict]], exclude_substrings: list[str]) -> list[list[dict]]:
    """Quita las features cuyo nombre contenga alguno de los substrings dados.

    Usado por el estudio de ablación: permite re-entrenar el modelo sin un grupo
    de features (ej. sin gazetteers) y medir cuánto aporta ese grupo.
    """
    return [
        [
            {k: v for k, v in feats.items() if not any(s in k for s in exclude_substrings)}
            for feats in seq
        ]
        for seq in X
    ]
