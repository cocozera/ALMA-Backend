"""Genera datos de entrenamiento para el modelo CRF a partir del dataset maestro.

Cada registro del maestro se convierte en secuencias sintéticas de tokens que
simulan el texto que un OCR extrae de una caja de medicamento: marca, principio
activo y dosis mezclados con ruido realista (lote, vencimiento, leyendas legales,
laboratorio, códigos) y errores típicos de OCR.

Etiquetado BIO con 4 entidades: MARCA, DROGA, DOSIS y O (ruido).

La partición train/test se hace POR MEDICAMENTO (no por secuencia), de modo que
el conjunto de test contiene únicamente medicamentos nunca vistos en el
entrenamiento. Los gazetteers se construyen solo con el split de train.

Salidas en data/processed/:
    train.conll, test.conll          (token \t etiqueta, secuencias separadas por línea en blanco)
    gazetteer_marcas.txt, gazetteer_drogas.txt

Uso:
    python src/alma_model/generate_training_data.py
"""

from __future__ import annotations

import csv
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data" / "processed" / "medicamentos_master.csv"
OUT_DIR = ROOT / "data" / "processed"

SEED = 42
SEQS_PER_RECORD = 2
TEST_FRACTION = 0.2
P_CORRUPT = 0.12  # probabilidad de corromper un token con ruido de OCR

# Confusiones de caracteres frecuentes en OCR (sección 2.1.10 de la tesis).
OCR_CONFUSIONS = {
    "O": "0", "0": "O", "o": "0",
    "I": "1", "l": "1", "1": "l",
    "S": "5", "5": "S",
    "B": "8", "8": "B",
    "E": "3",
    "G": "6",
    "Z": "2",
}


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def norm(text: str) -> str:
    return strip_accents(text.lower().strip())


def tokenize(text: str) -> list[str]:
    return text.split()


# ---------------------------------------------------------------------------
# Corrupción tipo OCR
# ---------------------------------------------------------------------------

def corrupt_token(token: str, rng: random.Random) -> str:
    """Aplica una corrupción típica de OCR a un token."""
    mode = rng.random()
    chars = list(token)
    if mode < 0.45:  # confusión de caracteres (O->0, l->1, ...)
        candidates = [i for i, c in enumerate(chars) if c in OCR_CONFUSIONS]
        if candidates:
            i = rng.choice(candidates)
            chars[i] = OCR_CONFUSIONS[chars[i]]
        return "".join(chars)
    if mode < 0.65:  # pérdida de tildes
        return strip_accents(token)
    if mode < 0.80 and len(chars) > 3:  # pérdida de un carácter
        del chars[rng.randrange(len(chars))]
        return "".join(chars)
    if mode < 0.90:  # alteración de mayúsculas
        return token.swapcase() if rng.random() < 0.3 else token.lower()
    if len(chars) > 2:  # duplicación de un carácter
        i = rng.randrange(len(chars))
        chars.insert(i, chars[i])
    return "".join(chars)


P_SPLIT = 0.02   # el OCR parte un token: "Paracetamol" -> "Parace" "tamol"
P_MERGE = 0.015  # el OCR fusiona tokens contiguos: "500" "mg" -> "500mg"


def corrupt_sequence(
    pairs: list[tuple[str, str]], rng: random.Random
) -> list[tuple[str, str]]:
    """Aplica corrupciones de OCR sobre la secuencia etiquetada completa."""
    # 1) Corrupción a nivel carácter
    out = [
        (corrupt_token(t, rng) if rng.random() < P_CORRUPT else t, lab)
        for t, lab in pairs
    ]
    # 2) Tokens partidos (la segunda mitad hereda la continuación I- de la entidad)
    split_out: list[tuple[str, str]] = []
    for tok, lab in out:
        if len(tok) > 4 and rng.random() < P_SPLIT:
            cut = rng.randint(2, len(tok) - 2)
            cont = lab.replace("B-", "I-") if lab != "O" else "O"
            split_out.extend([(tok[:cut], lab), (tok[cut:], cont)])
        else:
            split_out.append((tok, lab))
    # 3) Tokens fusionados (solo dentro de la misma entidad o entre ruido)
    merged: list[tuple[str, str]] = []
    i = 0
    while i < len(split_out):
        tok, lab = split_out[i]
        if i + 1 < len(split_out) and rng.random() < P_MERGE:
            ntok, nlab = split_out[i + 1]
            misma_entidad = lab != "O" and nlab != "O" and lab[2:] == nlab[2:]
            if misma_entidad or (lab == "O" and nlab == "O"):
                merged.append((tok + ntok, lab))
                i += 2
                continue
        merged.append((tok, lab))
        i += 1
    return merged


# ---------------------------------------------------------------------------
# Segmentos de entidades y ruido
# ---------------------------------------------------------------------------

def bio(tokens: list[str], entity: str) -> list[tuple[str, str]]:
    return [
        (tok, ("B-" if i == 0 else "I-") + entity)
        for i, tok in enumerate(tokens)
    ]


def o_seg(tokens: list[str]) -> list[tuple[str, str]]:
    return [(tok, "O") for tok in tokens]


def marca_segment(row: dict, rng: random.Random) -> list[tuple[str, str]]:
    marca = row["nombre_comercial"]
    # Si la dosis está embebida en la marca ("IBUPIRAC 600 MG"), se quita:
    # se genera como segmento DOSIS aparte para no contaminar la clase MARCA.
    if row["dosis"] and norm(row["dosis"]) in norm(marca):
        idx = norm(marca).find(norm(row["dosis"]))
        marca = (marca[:idx] + marca[idx + len(row["dosis"]):]).strip()
    if not marca:
        marca = row["nombre_comercial"]
    return bio(tokenize(marca), "MARCA")


def droga_segments(row: dict, rng: random.Random) -> list[list[tuple[str, str]]]:
    """El principio activo puede ser compuesto ("ibuprofeno+clorzoxazona")."""
    segments = []
    for mention in re.split(r"\s*\+\s*", row["principio_activo"]):
        mention = mention.strip()
        if not mention or norm(mention) == "accesorio":
            continue
        style = rng.random()
        if style < 0.4:
            mention = mention.title()
        elif style < 0.7:
            mention = mention.upper()
        segments.append(bio(tokenize(mention), "DROGA"))
    return segments


def dosis_segment(row: dict, rng: random.Random) -> list[tuple[str, str]] | None:
    dosis = row["dosis"]
    if not dosis:
        return None
    style = rng.random()
    if style < 0.3:
        dosis = dosis.upper()
    elif style < 0.4:
        dosis = dosis.replace(" ", "")  # "500mg" sin espacio
    return bio(tokenize(dosis), "DOSIS")


MESES = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]

LEYENDAS = [
    "Industria Argentina",
    "Venta bajo receta",
    "Venta libre",
    "Venta bajo receta archivada",
    "Mantener alejado del alcance de los niños",
    "Conservar en lugar seco a temperatura menor a 30 C",
    "Conservar entre 2 y 8 C",
    "Leer atentamente el prospecto adjunto",
    "Ante cualquier duda consulte a su médico",
    "Uso adulto",
    "Vía oral",
    "Uso externo",
    "Administración sublingual",
    "Medicamento Ley 16.463",
    "Especialidad medicinal autorizada por el Ministerio de Salud",
]


def noise_segments(row: dict, rng: random.Random) -> list[list[tuple[str, str]]]:
    """Genera segmentos de ruido realista para una caja."""
    pool: list[list[str]] = []

    # Lote y vencimiento
    lote = rng.choice(["Lote:", "Lote", "L:", "LOTE"])
    pool.append([lote, f"{rng.choice('ABCDEFT')}{rng.randint(1000, 99999)}"])
    vto = rng.choice(["Vto:", "Vto.", "Vence:", "VTO"])
    pool.append([vto, f"{rng.choice(MESES)}/{rng.randint(2026, 2029)}"])

    # Presentación / contenido (sin la dosis, que va como entidad aparte)
    presentacion = row["presentacion"]
    if row["dosis"] and norm(row["dosis"]) in norm(presentacion):
        idx = norm(presentacion).find(norm(row["dosis"]))
        presentacion = (
            presentacion[:idx] + presentacion[idx + len(row["dosis"]):]
        ).strip()
    if presentacion:
        pool.append(tokenize(presentacion))

    # Laboratorio
    if row["laboratorio"]:
        prefijo = rng.choice([[], ["Laboratorio"], ["Lab."]])
        pool.append(prefijo + tokenize(row["laboratorio"]))

    # Certificado / códigos
    pool.append(["Certificado", "N°", str(rng.randint(30000, 70000))])
    if rng.random() < 0.5:
        pool.append([str(rng.randint(10**12, 10**13 - 1))])  # código de barras

    # Leyendas legales
    for leyenda in rng.sample(LEYENDAS, k=rng.randint(2, 4)):
        pool.append(tokenize(leyenda))

    k = rng.randint(3, min(6, len(pool)))
    return [o_seg(tokens) for tokens in rng.sample(pool, k)]


# ---------------------------------------------------------------------------
# Armado de secuencias
# ---------------------------------------------------------------------------

def build_sequence(row: dict, rng: random.Random) -> list[tuple[str, str]]:
    """Arma una secuencia tipo-caja: entidades + ruido en orden semi-realista."""
    segments: list[tuple[float, list[tuple[str, str]]]] = []

    # Orden canónico de una caja: marca arriba, dosis pegada, droga debajo.
    # El jitter introduce variación de diseño entre cajas.
    segments.append((0.10 + rng.uniform(0, 0.15), marca_segment(row, rng)))
    dosis = dosis_segment(row, rng)
    if dosis:
        segments.append((0.20 + rng.uniform(0, 0.25), dosis))
    for seg in droga_segments(row, rng):
        segments.append((0.30 + rng.uniform(0, 0.25), seg))
    for seg in noise_segments(row, rng):
        segments.append((rng.uniform(0, 1), seg))

    segments.sort(key=lambda s: s[0])

    sequence: list[tuple[str, str]] = []
    for _, seg in segments:
        sequence.extend(seg)
    return corrupt_sequence(sequence, rng)


def write_conll(path: Path, sequences: list[list[tuple[str, str]]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for seq in sequences:
            for token, label in seq:
                f.write(f"{token}\t{label}\n")
            f.write("\n")


def main() -> None:
    rng = random.Random(SEED)

    with open(MASTER, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if norm(r["principio_activo"]) != "accesorio"]

    rng.shuffle(rows)
    n_test = int(len(rows) * TEST_FRACTION)
    test_rows, train_rows = rows[:n_test], rows[n_test:]

    train_seqs, test_seqs = [], []
    for rows_split, seqs in ((train_rows, train_seqs), (test_rows, test_seqs)):
        for row in rows_split:
            for _ in range(SEQS_PER_RECORD):
                seqs.append(build_sequence(row, rng))
    rng.shuffle(train_seqs)

    write_conll(OUT_DIR / "train.conll", train_seqs)
    write_conll(OUT_DIR / "test.conll", test_seqs)

    # Gazetteers: solo con medicamentos de train para no filtrar información
    # del test (el modelo debe generalizar a medicamentos no vistos).
    marcas = {norm(t) for r in train_rows for t in tokenize(r["nombre_comercial"])}
    drogas = {
        norm(t)
        for r in train_rows
        for mention in re.split(r"\s*\+\s*", r["principio_activo"])
        for t in tokenize(mention)
    }
    (OUT_DIR / "gazetteer_marcas.txt").write_text("\n".join(sorted(marcas)), "utf-8")
    (OUT_DIR / "gazetteer_drogas.txt").write_text("\n".join(sorted(drogas)), "utf-8")

    print(f"Medicamentos: {len(train_rows)} train / {len(test_rows)} test")
    print(f"Secuencias:   {len(train_seqs)} train / {len(test_seqs)} test")
    print(f"Gazetteers:   {len(marcas)} tokens de marca, {len(drogas)} tokens de droga")
    tokens = sum(len(s) for s in train_seqs)
    print(f"Tokens de entrenamiento: {tokens}")


if __name__ == "__main__":
    main()
