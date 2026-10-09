from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from alma_model.pipeline import Identificacion

ACTIVO = os.getenv("ALMA_DEBUG_LOG") == "1"

_ROOT = Path(__file__).resolve().parents[2]
ARCHIVO = _ROOT / "data" / "debug" / "escaneos.jsonl"


def _campo(campo) -> dict | None:
    if campo is None:
        return None
    return {
        "valor": campo.valor,
        "confianza": round(campo.confianza, 4),
        "texto_ocr": campo.texto_ocr,
        "verificado": campo.verificado,
    }


def registrar(texto_ocr: str, confianza_ocr: float, ident: Identificacion) -> None:
    if not ACTIVO:
        return
    registro = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "texto_ocr": texto_ocr,
        "confianza_ocr": round(confianza_ocr, 1),
        "resultado": {
            "confiable": ident.confiable,
            "marca": _campo(ident.marca),
            "droga": _campo(ident.droga),
            "dosis": _campo(ident.dosis),
            "alertas": ident.alertas,
            "advertencias": ident.advertencias,
        },
    }
    print(f"[DEBUG escaneo] OCR crudo: {texto_ocr!r}")
    print(f"[DEBUG escaneo] resultado: {registro['resultado']}")
    try:
        ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
        with open(ARCHIVO, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[DEBUG escaneo] no se pudo guardar: {e}")


def leer_ultimos(n: int = 50) -> list[dict]:
    # Devuelve los últimos n escaneos guardados (para el endpoint de revisión).
    if not ARCHIVO.exists():
        return []
    lineas = ARCHIVO.read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lineas[-n:]]
