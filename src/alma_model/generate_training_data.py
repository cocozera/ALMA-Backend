"""Genera datos de entrenamiento para el modelo CRF a partir del dataset maestro.

Cada registro del maestro se convierte en secuencias sintéticas de tokens que
simulan el texto que un OCR extrae de una caja de medicamento real comercializada
en Argentina: marca, principio activo y dosis mezclados con ruido realista y
errores típicos de OCR.

Elementos de realismo simulados:
- Lote, vencimiento, certificado, código de barras, precio (PVP), teléfono 0800,
  sitio web del laboratorio, leyendas legales y de conservación.
- Fórmula cualicuantitativa ("Cada comprimido contiene: paracetamol 500 mg"):
  la droga y la dosis aparecen embebidas dentro de una oración de ruido.
- Clases terapéuticas ("Analgésico", "Antibiótico"): negativos difíciles que se
  parecen a un principio activo pero son ruido.
- La marca puede aparecer repetida (frente, lateral y techo de la caja).
- Lecturas parciales: a veces el OCR no captura el principio activo.
- Basura de OCR: símbolos sueltos que dejan logos y gráficos.
- Errores de caracteres: confusiones O/0, l/1, S/5, tildes perdidas, caracteres
  caídos o duplicados, tokens partidos ("Parace tamol") y fusionados ("500mg").

Etiquetado BIO con 4 clases: MARCA, DROGA, DOSIS y O (ruido).

La partición train/test se hace POR MEDICAMENTO (no por secuencia): el test
contiene únicamente medicamentos nunca vistos en el entrenamiento. Los gazetteers
se construyen solo con el split de train.

Salidas en data/processed/:
    train.conll, test.conll        (token \t etiqueta, secuencias separadas por línea en blanco)
    train_groups.txt               (índice de medicamento de cada secuencia de train,
                                    para validación cruzada agrupada)
    test_ruido_XX.conll            (el mismo test regenerado con XX% de corrupción OCR,
                                    para la curva de robustez)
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
MASTER = ROOT / "data" / "maestro" / "medicamentos_master.csv"
OUT_DIR = ROOT / "data" / "entrenamiento"
GAZ_DIR = ROOT / "data" / "gazetteers"

SEED = 42
SEQS_PER_RECORD = 3
TEST_FRACTION = 0.2

# Probabilidades base de corrupción OCR
P_CORRUPT = 0.12  # corrupción a nivel carácter por token
P_SPLIT = 0.02    # el OCR parte un token: "Paracetamol" -> "Parace" "tamol"
P_MERGE = 0.015   # el OCR fusiona tokens contiguos: "500" "mg" -> "500mg"

# Niveles de corrupción para la curva de robustez (0% a 40%)
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]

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

JUNK_TOKENS = ["|", "~", "®", "™", "*", "•", "—", "]", "((", "^"]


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


def corrupt_sequence(
    pairs: list[tuple[str, str]],
    rng: random.Random,
    p_corrupt: float = P_CORRUPT,
    p_split: float = P_SPLIT,
    p_merge: float = P_MERGE,
) -> list[tuple[str, str]]:
    """Aplica corrupciones de OCR sobre la secuencia etiquetada completa."""
    # 1) Corrupción a nivel carácter
    out = [
        (corrupt_token(t, rng) if rng.random() < p_corrupt else t, lab)
        for t, lab in pairs
    ]
    # 2) Tokens partidos (la segunda mitad hereda la continuación I- de la entidad)
    split_out: list[tuple[str, str]] = []
    for tok, lab in out:
        if len(tok) > 4 and rng.random() < p_split:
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
        if i + 1 < len(split_out) and rng.random() < p_merge:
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
# Segmentos de entidades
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
    if rng.random() < 0.15:  # algunas cajas imprimen la marca en Title Case
        marca = marca.title()
    return bio(tokenize(marca), "MARCA")


def droga_mentions(row: dict) -> list[str]:
    """El principio activo puede ser compuesto ("ibuprofeno+clorzoxazona")."""
    return [
        m.strip()
        for m in re.split(r"\s*\+\s*", row["principio_activo"])
        if m.strip() and norm(m) != "accesorio"
    ]


def droga_segments(row: dict, rng: random.Random) -> list[list[tuple[str, str]]]:
    segments = []
    for mention in droga_mentions(row):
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


def formula_segment(row: dict, rng: random.Random) -> list[tuple[str, str]] | None:
    """Fórmula cualicuantitativa: entidades embebidas dentro de una oración de ruido.

    "Cada comprimido recubierto contiene: paracetamol 500 mg excipientes c.s."
    Es el caso difícil real: el contexto inmediato de la droga es texto legal.
    """
    mentions = droga_mentions(row)
    if not mentions:
        return None
    intro = rng.choice(
        [
            ["Cada", "comprimido", "contiene:"],
            ["Cada", "comprimido", "recubierto", "contiene:"],
            ["Cada", "cápsula", "contiene:"],
            ["Cada", "5", "ml", "contienen:"],
            ["Fórmula:", "cada", "unidad", "contiene"],
        ]
    )
    seg = o_seg(intro)
    for mention in mentions:
        seg.extend(bio(tokenize(mention.lower()), "DROGA"))
    if row["dosis"]:
        seg.extend(bio(tokenize(row["dosis"]), "DOSIS"))
    if rng.random() < 0.6:
        seg.extend(o_seg(["excipientes", "c.s."]))
    return seg


# ---------------------------------------------------------------------------
# Segmentos de ruido
# ---------------------------------------------------------------------------

MESES = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]

LEYENDAS = [
    "Industria Argentina",
    "Venta bajo receta",
    "Venta libre",
    "Venta bajo receta archivada",
    "Mantener alejado del alcance de los niños",
    "Mantener este y todos los medicamentos fuera del alcance de los niños",
    "Conservar en lugar seco a temperatura menor a 30 C",
    "Conservar entre 2 y 8 C",
    "Proteger de la luz",
    "Leer atentamente el prospecto adjunto",
    "Ante cualquier duda consulte a su médico y/o farmacéutico",
    "No usar después de la fecha de vencimiento",
    "Uso adulto",
    "Uso pediátrico",
    "Vía oral",
    "Uso externo",
    "Administración sublingual",
    "Medicamento Ley 16.463",
    "Especialidad medicinal autorizada por el Ministerio de Salud",
    "M.S. y A.S. Res. N 155/98",
    "Este medicamento debe ser usado bajo prescripción médica",
]

# Clases terapéuticas: se imprimen bajo la marca y se parecen a un principio
# activo (negativos difíciles para la clase DROGA).
CLASES_TERAPEUTICAS = [
    "Analgésico",
    "Antifebril",
    "Analgésico - Antifebril",
    "Antiinflamatorio",
    "Antibiótico",
    "Antialérgico",
    "Antiácido",
    "Expectorante",
    "Antihipertensivo",
    "Anticonceptivo oral",
]


def noise_segments(row: dict, rng: random.Random) -> list[list[tuple[str, str]]]:
    """Genera segmentos de ruido realista para una caja."""
    pool: list[list[str]] = []

    # Lote y vencimiento
    lote = rng.choice(["Lote:", "Lote", "L:", "LOTE", "Lote/Lot:"])
    pool.append([lote, f"{rng.choice('ABCDEFT')}{rng.randint(1000, 99999)}"])
    vto = rng.choice(["Vto:", "Vto.", "Vence:", "VTO", "Venc.:"])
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
    if rng.random() < 0.3:
        pool.append(["Contenido:", str(rng.choice([10, 20, 30, 60])), "comprimidos"])

    # Laboratorio, web y teléfono
    if row["laboratorio"]:
        prefijo = rng.choice([[], ["Laboratorio"], ["Lab."]])
        pool.append(prefijo + tokenize(row["laboratorio"]))
        lab_slug = re.sub(r"[^a-z]", "", norm(row["laboratorio"]))[:12]
        if lab_slug and rng.random() < 0.4:
            pool.append([f"www.{lab_slug}.com.ar"])
    if rng.random() < 0.3:
        pool.append([f"0800-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"])

    # Clase terapéutica (negativo difícil para DROGA)
    if rng.random() < 0.5:
        pool.append(tokenize(rng.choice(CLASES_TERAPEUTICAS)))

    # Certificado / códigos / precio
    pool.append(["Certificado", "N°", str(rng.randint(30000, 70000))])
    if rng.random() < 0.5:
        pool.append([str(rng.randint(10**12, 10**13 - 1))])  # código de barras
    if rng.random() < 0.25:
        pool.append(["PVP", "$", f"{rng.randint(1000, 90000)},{rng.randint(0, 99):02d}"])

    # Basura de OCR (logos, gráficos)
    if rng.random() < 0.35:
        pool.append([rng.choice(JUNK_TOKENS)])

    # Leyendas legales
    for leyenda in rng.sample(LEYENDAS, k=rng.randint(2, 5)):
        pool.append(tokenize(leyenda))

    k = rng.randint(4, min(8, len(pool)))
    return [o_seg(tokens) for tokens in rng.sample(pool, k)]


# ---------------------------------------------------------------------------
# Armado de secuencias
# ---------------------------------------------------------------------------

def build_sequence(
    row: dict,
    rng: random.Random,
    p_corrupt: float = P_CORRUPT,
    p_split: float = P_SPLIT,
    p_merge: float = P_MERGE,
) -> list[tuple[str, str]]:
    """Arma una secuencia tipo-caja: entidades + ruido en orden semi-realista."""
    segments: list[tuple[float, list[tuple[str, str]]]] = []

    # Orden canónico de una caja: marca arriba, dosis pegada, droga debajo.
    # El jitter introduce variación de diseño entre cajas.
    segments.append((0.10 + rng.uniform(0, 0.15), marca_segment(row, rng)))
    if rng.random() < 0.35:  # la marca suele repetirse en el lateral de la caja
        segments.append((rng.uniform(0.5, 1.0), marca_segment(row, rng)))

    dosis = dosis_segment(row, rng)
    if dosis:
        segments.append((0.20 + rng.uniform(0, 0.25), dosis))

    # Lectura parcial: a veces el OCR no captura el principio activo suelto
    if rng.random() > 0.08:
        for seg in droga_segments(row, rng):
            segments.append((0.30 + rng.uniform(0, 0.25), seg))

    # Fórmula cualicuantitativa (entidades embebidas en texto legal)
    if rng.random() < 0.4:
        formula = formula_segment(row, rng)
        if formula:
            segments.append((rng.uniform(0.5, 1.0), formula))

    for seg in noise_segments(row, rng):
        segments.append((rng.uniform(0, 1), seg))

    segments.sort(key=lambda s: s[0])

    sequence: list[tuple[str, str]] = []
    for _, seg in segments:
        sequence.extend(seg)
    return corrupt_sequence(sequence, rng, p_corrupt, p_split, p_merge)


def write_conll(path: Path, sequences: list[list[tuple[str, str]]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for seq in sequences:
            for token, label in seq:
                f.write(f"{token}\t{label}\n")
            f.write("\n")


def load_split() -> tuple[list[dict], list[dict]]:
    """Partición determinística train/test por medicamento (siempre la misma)."""
    with open(MASTER, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if norm(r["principio_activo"]) != "accesorio"]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    n_test = int(len(rows) * TEST_FRACTION)
    return rows[n_test:], rows[:n_test]  # train, test


def main() -> None:
    train_rows, test_rows = load_split()
    rng = random.Random(SEED)

    # Train: se conserva el orden por medicamento y se registra el grupo de cada
    # secuencia para poder hacer validación cruzada agrupada por medicamento.
    train_seqs, groups = [], []
    for med_idx, row in enumerate(train_rows):
        for _ in range(SEQS_PER_RECORD):
            train_seqs.append(build_sequence(row, rng))
            groups.append(med_idx)
    write_conll(OUT_DIR / "train.conll", train_seqs)
    (OUT_DIR / "train_groups.txt").write_text("\n".join(map(str, groups)), "utf-8")

    test_seqs = [
        build_sequence(row, rng)
        for row in test_rows
        for _ in range(SEQS_PER_RECORD)
    ]
    write_conll(OUT_DIR / "test.conll", test_seqs)

    # Variantes del test con niveles crecientes de corrupción OCR, para la
    # curva de robustez. Mismos medicamentos, mismo generador, distinto ruido.
    for level in NOISE_LEVELS:
        rng_level = random.Random(SEED * 1000 + int(level * 100))
        scale = level / P_CORRUPT if P_CORRUPT else 0
        seqs = [
            build_sequence(
                row,
                rng_level,
                p_corrupt=level,
                p_split=P_SPLIT * scale,
                p_merge=P_MERGE * scale,
            )
            for row in test_rows
            for _ in range(SEQS_PER_RECORD)
        ]
        write_conll(OUT_DIR / f"test_ruido_{int(level * 100):02d}.conll", seqs)

    # Gazetteers: solo con medicamentos de train para no filtrar información
    # del test (el modelo debe generalizar a medicamentos no vistos).
    marcas = {norm(t) for r in train_rows for t in tokenize(r["nombre_comercial"])}
    drogas = {
        norm(t)
        for r in train_rows
        for mention in droga_mentions(r)
        for t in tokenize(mention)
    }
    GAZ_DIR.mkdir(parents=True, exist_ok=True)
    (GAZ_DIR / "gazetteer_marcas.txt").write_text("\n".join(sorted(marcas)), "utf-8")
    (GAZ_DIR / "gazetteer_drogas.txt").write_text("\n".join(sorted(drogas)), "utf-8")

    print(f"Medicamentos: {len(train_rows)} train / {len(test_rows)} test")
    print(f"Secuencias:   {len(train_seqs)} train / {len(test_seqs)} test")
    print(f"Variantes de ruido para robustez: {[f'{int(l*100)}%' for l in NOISE_LEVELS]}")
    print(f"Gazetteers:   {len(marcas)} tokens de marca, {len(drogas)} tokens de droga")
    tokens = sum(len(s) for s in train_seqs)
    print(f"Tokens de entrenamiento: {tokens}")


if __name__ == "__main__":
    main()
