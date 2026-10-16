from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from alma_model.evaluacion import calificar
from alma_model.pipeline import fusionar, identificar

ROOT = Path(__file__).resolve().parents[2]
CACHE_FOTOS = ROOT / "data" / "cache" / "ocr_easy.json"
VERDAD_FOTOS = ROOT / "data" / "fotos" / "verdad.csv"
DIR = ROOT / "data" / "uso_real"
# El registro de diagnóstico ya no existe; lo que juntó quedó guardado acá.
DEBUG_LOG = DIR / "escaneos_debug.jsonl"
CAPTURAS = DIR / "capturas.csv"
VERDAD_CAJAS = DIR / "verdad_cajas.csv"

COLUMNAS_CAPTURAS = ["id", "origen", "fecha", "caja_sugerida", "caja", "texto_ocr"]
COLUMNAS_VERDAD = ["caja", "marca", "droga", "dosis", "usada_para_ajustar", "en_fotos_94"]

USADAS_PARA_AJUSTAR = {"ENANTYUM", "SINTROM", "LOSACOR"}

VARIAS = "VARIAS"  # una captura con dos envases distintos
SIN_CAJA = "?"


def _id(texto: str) -> str:
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:10]


def _tomas(texto: str) -> list[str]:
    # La API une el texto de las tomas de una multi-captura con saltos de línea.
    return [t for t in texto.split("\n") if t.strip()]


def identificar_captura(texto: str):
    # Reproduce lo que hizo la API: una identificación por toma y la fusión.
    return fusionar([(identificar(t), t) for t in _tomas(texto)])


def _desde_debug() -> list[dict]:
    if not DEBUG_LOG.exists():
        return []
    salida = []
    with open(DEBUG_LOG, encoding="utf-8") as f:
        for linea in f:
            if linea.strip():
                e = json.loads(linea)
                salida.append({"origen": "debug", "fecha": e["ts"][:10],
                               "texto_ocr": e["texto_ocr"]})
    return salida


def _desde_base() -> list[dict]:
    try:
        from sqlalchemy import select

        from alma_db.database import SessionLocal
        from alma_db.models import Escaneo

        with SessionLocal() as db:
            filas = db.execute(
                select(Escaneo.fecha, Escaneo.texto_ocr)
                .where(Escaneo.texto_ocr.isnot(None))
            ).all()
    except Exception as e:  # noqa: BLE001 — cualquier fallo de conexión
        print(f"[uso_real] base no disponible, se omite: {e.__class__.__name__}")
        return []
    return [{"origen": "base", "fecha": f.date().isoformat(), "texto_ocr": t}
            for f, t in filas]


def recolectar() -> list[dict]:
    with open(CACHE_FOTOS, encoding="utf-8") as f:
        ya_evaluadas = {v["texto"] for v in json.load(f).values()}
    vistas: set[str] = set()
    capturas = []
    for c in _desde_debug() + _desde_base():
        texto = c["texto_ocr"].strip()
        if not texto or texto in vistas:
            continue
        if all(t in ya_evaluadas for t in _tomas(texto)):
            continue
        vistas.add(texto)
        capturas.append({**c, "texto_ocr": texto, "id": _id(texto)})
    return capturas


def sugerir_caja(texto: str) -> str:
    ident = identificar_captura(texto)
    if any("envases distintos" in a for a in ident.alertas):
        return VARIAS
    if ident.marca is not None and ident.marca.valor:
        return ident.marca.valor.split()[0].upper()
    return SIN_CAJA


def _leer(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _escribir(path: Path, filas: list[dict], columnas: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def exportar() -> tuple[int, int]:
    previas = {f["id"]: f for f in _leer(CAPTURAS)}
    capturas = []
    for c in recolectar():
        sugerida = sugerir_caja(c["texto_ocr"])
        caja = previas[c["id"]]["caja"] if c["id"] in previas else sugerida
        capturas.append({**c, "caja_sugerida": sugerida, "caja": caja})
    capturas.sort(key=lambda c: (c["caja"], c["fecha"]))
    _escribir(CAPTURAS, capturas, COLUMNAS_CAPTURAS)

    marcas_94 = {r["marca"].split()[0].upper() for r in _leer(VERDAD_FOTOS) if r["marca"]}
    verdad = {f["caja"]: f for f in _leer(VERDAD_CAJAS)}
    for caja in sorted({c["caja"] for c in capturas} - {VARIAS, SIN_CAJA}):
        verdad.setdefault(caja, {
            "caja": caja, "marca": "", "droga": "", "dosis": "",
            "usada_para_ajustar": "si" if caja in USADAS_PARA_AJUSTAR else "no",
            "en_fotos_94": "si" if caja in marcas_94 else "no",
        })
    en_uso = {c["caja"] for c in capturas}
    verdad = {
        k: f for k, f in verdad.items()
        if k in en_uso or f["marca"] or f["droga"] or f["dosis"]
    }
    _escribir(VERDAD_CAJAS, sorted(verdad.values(), key=lambda f: f["caja"]),
              COLUMNAS_VERDAD)
    return len(capturas), len(verdad)


def evaluar() -> list[dict]:
    verdad = {
        f["caja"]: f for f in _leer(VERDAD_CAJAS)
        if f["marca"] or f["droga"] or f["dosis"]
    }
    resultados = []
    for c in _leer(CAPTURAS):
        v = verdad.get(c["caja"])
        if v is None:
            continue
        ident = identificar_captura(c["texto_ocr"])
        resultados.append({
            "id": c["id"],
            "caja": c["caja"],
            "tomas": len(_tomas(c["texto_ocr"])),
            "usada_para_ajustar": v["usada_para_ajustar"] == "si",
            "en_fotos_94": v["en_fotos_94"] == "si",
            "leido": {
                campo: (getattr(ident, campo).valor if getattr(ident, campo) else None)
                for campo in ("marca", "droga", "dosis")
            },
            "calificacion": calificar(ident, v),
        })
    return resultados


if __name__ == "__main__":
    n_capturas, n_cajas = exportar()
    print(f"{n_capturas} capturas -> {CAPTURAS}")
    print(f"{n_cajas} cajas -> {VERDAD_CAJAS}")
