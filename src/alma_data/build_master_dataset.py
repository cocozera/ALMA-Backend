"""Construye el dataset maestro de medicamentos unificando las tres fuentes:

1. Vademécum Nacional de Medicamentos (2018) - CSV, dosis en columna propia.
2. PAMI - Listado de medicamentos para farmacias - CSV, dosis embebida en la presentación.
3. PAMI - Listado de medicamentos para afiliados - XLSX, dosis embebida en la presentación.

Salida: data/processed/medicamentos_master.csv con esquema
    nombre_comercial, principio_activo, dosis, forma, presentacion, laboratorio, fuentes

Uso:
    python src/alma_data/build_master_dataset.py
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "medicamentos_master.csv"

# Dosis: "500 mg", "12.5 mg", "5/50 mg", "0.5%", "50mcg/ml", "0.05 mg/1 ml",
# "120 UI", "1 g", "500 mg/5 ml". Se busca al inicio de la presentación PAMI.
NUM = r"\d+(?:[.,]\d+)?"
UNIT = r"(?:mcg|µg|ug|mg|g|ui|u\.?i\.?|%)"
DOSIS_RE = re.compile(
    rf"(?P<dosis>{NUM}(?:\s*/\s*{NUM})*\s*{UNIT}(?:\s*/\s*(?:{NUM}\s*)?ml)?)",
    re.IGNORECASE,
)
# Cantidad de unidades al final: "x 30", "x 2.5ml", "x 1+a.x 1"
CANTIDAD_RE = re.compile(r"\s*x\s*\d.*$", re.IGNORECASE)


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def norm_key(text: str) -> str:
    """Clave de normalización para deduplicar entre fuentes."""
    text = strip_accents(text.lower().strip())
    text = text.replace(",", ".")
    return re.sub(r"\s+", " ", text)


def clean(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def parse_presentacion(presentacion: str) -> tuple[str, str]:
    """Extrae (dosis, forma) de una presentación PAMI.

    "16 mg comp.x 30"  -> ("16 mg", "comp.")
    "caps.blandas x 28" -> ("", "caps.blandas")
    """
    resto = presentacion
    dosis = ""
    m = DOSIS_RE.search(resto)
    if m and m.start() <= 4:  # la dosis aparece al inicio (tolera prefijos como "AP ")
        dosis = clean(m.group("dosis"))
        resto = resto[: m.start()] + resto[m.end():]
    forma = clean(CANTIDAD_RE.sub("", resto))
    return dosis, forma


def read_vademecum() -> list[dict]:
    rows = []
    with open(RAW / "vademecum_2018.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "nombre_comercial": clean(r["nombre_comercial"]),
                    "principio_activo": clean(r["nombre_generico"]),
                    "dosis": clean(r["concentracion"]),
                    "forma": clean(r["forma_farmaceutica"]),
                    "presentacion": clean(r["presentacion"]),
                    "laboratorio": clean(r["laboratorio_titular"]),
                    "fuente": "vademecum_2018",
                }
            )
    return rows


def read_pami_farmacias() -> list[dict]:
    rows = []
    with open(RAW / "pami_farmacias.csv", encoding="latin-1") as f:
        for r in csv.DictReader(f, delimiter=";"):
            presentacion = clean(r["PRESENTACION"])
            dosis, forma = parse_presentacion(presentacion)
            rows.append(
                {
                    "nombre_comercial": clean(r["MARCA COMERCIAL"]),
                    "principio_activo": clean(r["PRINCIPIO ACTIVO"]),
                    "dosis": dosis,
                    "forma": forma,
                    "presentacion": presentacion,
                    "laboratorio": clean(r["LABORATORIO"]),
                    "fuente": "pami_farmacias",
                }
            )
    return rows


def read_pami_afiliados() -> list[dict]:
    wb = openpyxl.load_workbook(RAW / "pami_afiliados.xlsx", read_only=True)
    ws = wb.active
    it = ws.iter_rows(values_only=True)
    header = [clean(h) for h in next(it)]
    idx = {h: i for i, h in enumerate(header)}
    rows = []
    for r in it:
        if not r or not r[idx["MARCA"]]:
            continue
        presentacion = clean(r[idx["PRESENTACION"]])
        dosis, forma = parse_presentacion(presentacion)
        rows.append(
            {
                "nombre_comercial": clean(r[idx["MARCA"]]),
                "principio_activo": clean(r[idx["DROGA"]]),
                "dosis": dosis,
                "forma": forma,
                "presentacion": presentacion,
                "laboratorio": clean(r[idx["LABORATORIO"]]),
                "fuente": "pami_afiliados",
            }
        )
    wb.close()
    return rows


def merge(all_rows: list[dict]) -> list[dict]:
    """Deduplica por (marca, principio activo, dosis) normalizados.

    Ante duplicados conserva la fila más completa y acumula las fuentes.
    """
    merged: dict[tuple, dict] = {}
    for row in all_rows:
        # Filas corruptas en los archivos fuente (ej. línea partida en el CSV del VNM).
        if not row["nombre_comercial"] or not row["principio_activo"]:
            continue
        # Backfill: marcas tipo "IBUPIRAC 600 MG" traen la dosis en el nombre.
        # Se excluyen accesorios ("ULTRAFINE 30G" es calibre de aguja, no dosis).
        if not row["dosis"] and norm_key(row["principio_activo"]) != "accesorio":
            m = DOSIS_RE.search(row["nombre_comercial"])
            if m:
                row["dosis"] = clean(m.group("dosis"))
        key = (
            norm_key(row["nombre_comercial"]),
            norm_key(row["principio_activo"]),
            norm_key(row["dosis"]),
        )
        if key not in merged:
            merged[key] = {**row, "fuentes": {row["fuente"]}}
        else:
            kept = merged[key]
            kept["fuentes"].add(row["fuente"])
            # Completar campos vacíos con datos de la fila nueva.
            for field in ("dosis", "forma", "presentacion", "laboratorio"):
                if not kept[field] and row[field]:
                    kept[field] = row[field]
    result = []
    for row in merged.values():
        row["fuentes"] = "|".join(sorted(row.pop("fuentes")))
        row.pop("fuente")
        result.append(row)
    result.sort(key=lambda r: (norm_key(r["principio_activo"]), norm_key(r["nombre_comercial"])))
    return result


def report(all_rows: list[dict], master: list[dict]) -> None:
    por_fuente = Counter(r["fuente"] for r in all_rows)
    print("Filas leídas por fuente:")
    for fuente, n in por_fuente.items():
        print(f"  {fuente}: {n}")
    print(f"Total leídas: {len(all_rows)}")
    print(f"Registros únicos en el maestro: {len(master)}")

    con_dosis = sum(1 for r in master if r["dosis"])
    con_forma = sum(1 for r in master if r["forma"])
    print(f"Con dosis: {con_dosis} ({con_dosis / len(master):.1%})")
    print(f"Con forma: {con_forma} ({con_forma / len(master):.1%})")
    print(f"Marcas únicas: {len({norm_key(r['nombre_comercial']) for r in master})}")
    print(f"Principios activos únicos: {len({norm_key(r['principio_activo']) for r in master})}")


def main() -> None:
    all_rows = read_vademecum() + read_pami_farmacias() + read_pami_afiliados()
    master = merge(all_rows)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "nombre_comercial",
        "principio_activo",
        "dosis",
        "forma",
        "presentacion",
        "laboratorio",
        "fuentes",
    ]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(master)

    report(all_rows, master)
    print(f"\nDataset maestro escrito en {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
