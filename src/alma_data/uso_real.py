# Conjunto de evaluación de uso real: capturas hechas con la app.
#
# Las 94 fotos del conjunto de evaluación se sacaron a propósito para evaluar:
# buena luz, la caja centrada, sin apuro. La app, en cambio, recibe lo que la
# persona logra encuadrar con el teléfono: con el teclado de fondo, con dos cajas
# a la vez, movido. Este módulo junta esas capturas para medir el pipeline en
# esas condiciones.
#
# Fuentes:
#   - El registro de diagnóstico (data/debug/escaneos.jsonl), con las pruebas de
#     la app hechas mientras estuvo activo.
#   - La tabla escaneos de la base (texto_ocr), solo para registros anteriores
#     a oct 2026: desde entonces la base ya no guarda el texto del OCR.
#
# Solo se guarda el TEXTO OCR, nunca la imagen (no existe en ninguna fuente).
#
# PRIVACIDAD: ese texto es dato de salud y puede incluir datos personales
# impresos o de la escena (en una captura aparece un nombre). Por eso
# data/uso_real/ está fuera del repositorio; lo único que se versiona es el
# resultado agregado en data/resultados/resultados_uso_real.json.
#
# Flujo:
#   1. exportar()  -> data/uso_real/capturas.csv y verdad_cajas.csv, con la caja
#                     de cada captura SUGERIDA a partir de lo que leyó el
#                     pipeline. Una persona la revisa y completa la verdad.
#   2. evaluar()   -> calificación de cada captura contra la verdad de su caja.

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from alma_model.evaluacion import calificar
from alma_model.pipeline import fusionar, identificar

ROOT = Path(__file__).resolve().parents[2]
DEBUG_LOG = ROOT / "data" / "debug" / "escaneos.jsonl"
CACHE_FOTOS = ROOT / "data" / "cache" / "ocr_easy.json"
VERDAD_FOTOS = ROOT / "data" / "fotos" / "verdad.csv"
DIR = ROOT / "data" / "uso_real"
CAPTURAS = DIR / "capturas.csv"
VERDAD_CAJAS = DIR / "verdad_cajas.csv"

COLUMNAS_CAPTURAS = ["id", "origen", "fecha", "caja_sugerida", "caja", "texto_ocr"]
COLUMNAS_VERDAD = ["caja", "marca", "droga", "dosis", "usada_para_ajustar", "en_fotos_94"]

# Cajas con las que ya se ajustó el pipeline (sección 20 de la historia: el ®
# pegado a ENANTYUM, "Amg" de SINTROM, LOSACOR sin unidad). Sobre ellas el
# pipeline no es independiente y se informan aparte.
USADAS_PARA_AJUSTAR = {"ENANTYUM", "SINTROM", "LOSACOR"}

VARIAS = "VARIAS"  # una captura con dos envases distintos
SIN_CAJA = "?"


def _id(texto: str) -> str:
    # Identificador estable derivado del texto: al volver a exportar, las
    # etiquetas ya cargadas se conservan aunque cambie el orden de las fuentes.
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
    # La base es opcional: si no está disponible, se trabaja solo con el
    # registro de diagnóstico.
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
    # Capturas de uso real, sin repetidas y sin las que ya son parte de las 94
    # fotos (las pruebas de la API con esas imágenes también quedaron en el
    # registro, y no son uso real).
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
    # Propuesta de agrupación a partir de la marca que leyó el pipeline. Es
    # solo una sugerencia para acelerar el etiquetado: la confirma una persona.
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
    # Genera (o actualiza) los dos CSV de etiquetado. Es idempotente: lo que ya
    # se revisó a mano (la caja de cada captura y la verdad de cada caja) se
    # conserva; solo se agregan capturas y cajas nuevas.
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
    # Una caja que quedó sin capturas (porque se corrigió la agrupación) se
    # descarta, salvo que ya tenga verdad cargada: eso no se pierde nunca.
    en_uso = {c["caja"] for c in capturas}
    verdad = {
        k: f for k, f in verdad.items()
        if k in en_uso or f["marca"] or f["droga"] or f["dosis"]
    }
    _escribir(VERDAD_CAJAS, sorted(verdad.values(), key=lambda f: f["caja"]),
              COLUMNAS_VERDAD)
    return len(capturas), len(verdad)


def evaluar() -> list[dict]:
    # Califica cada captura cuya caja tenga verdad cargada. Las capturas
    # marcadas VARIAS o "?" quedan fuera: no hay una verdad única contra la cual
    # compararlas.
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
