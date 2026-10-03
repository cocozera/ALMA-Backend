# Genera datos de entrenamiento para el modelo CRF a partir del dataset maestro.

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


# Corrupción tipo OCR

def corrupt_token(token: str, rng: random.Random) -> str:
    # Aplica una corrupción típica de OCR a un token.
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
    # Aplica corrupciones de OCR sobre la secuencia etiquetada completa.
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


# Segmentos de entidades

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
    # El principio activo puede ser compuesto ("ibuprofeno+clorzoxazona").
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
    # Fórmula cualicuantitativa: entidades embebidas dentro de una oración de ruido.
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


# Segmentos de ruido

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
    # Genera segmentos de ruido realista para una caja.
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


# Ruido de escena
#
# Texto que no pertenece a la caja pero entra en la foto: lo que hay alrededor
# cuando la persona fotografía el envase sobre una mesa, un escritorio o una
# biblioteca. El generador original solo simulaba la caja, y el CRF nunca vio
# texto ajeno: ante una palabra con forma de marca al comienzo de la lectura la
# etiquetaba como marca (falla real del uso de la app: el teclado de fondo,
# "control option command", terminó comunicado como la marca "CONTROL").
#
# El vocabulario es GENÉRICO a propósito y no incluye las palabras de las
# capturas reales (ni teclas de teclado): si se entrenara con ellas y luego se
# midiera sobre esas mismas capturas, la mejora estaría inflada. Lo que se
# quiere saber es si el modelo aprende a reconocer texto fuera de contexto.

PALABRAS_DE_ESCENA = [
    "cuaderno", "agenda", "factura", "recibo", "ticket", "cocina", "living",
    "libro", "capítulo", "edición", "novela", "revista", "diario", "noticias",
    "deportes", "clima", "receta", "ingredientes", "horno", "heladera",
    "oferta", "promoción", "descuento", "total", "subtotal", "cuenta", "saldo",
    "tarjeta", "banco", "colegio", "escuela", "nombre", "fecha", "firma",
    "mensaje", "correo", "página", "índice", "tema", "grupo", "equipo",
    "proyecto", "trabajo", "reunión", "turno", "consultorio", "sala", "espera",
    "entrada", "salida", "ascensor", "baño", "cerrado", "abierto", "empuje",
    "tire", "silencio", "bienvenidos", "gracias", "importante", "atención",
    "cargador", "batería", "pantalla", "volumen", "canal", "menú",
    "inicio", "atrás", "siguiente", "aceptar", "cancelar", "nuevo", "guardar",
    "leche", "azúcar", "café", "yerba", "galletitas", "aceite", "harina",
    "jabón", "detergente", "lavandina", "toalla", "papel", "pañuelos",
]
TITULO_DE_ESCENA = [
    "El", "La", "Los", "Las", "Un", "Una", "Del", "Primer", "Gran", "Nuevo",
    "Viaje", "Camino", "Ciudad", "Noche", "Mar", "Tiempo", "Casa", "Jardín",
    "Secreto", "Historia", "Memorias", "Sombra", "Luz", "Invierno", "Verano",
]
CALLES = ["Av.", "Avenida", "Calle", "Pasaje", "Bv."]
NOMBRES_CALLE = [
    "Rivadavia", "Corrientes", "Belgrano", "Sarmiento", "Mitre", "San Martín",
    "Independencia", "Libertador", "Callao", "Córdoba", "Santa Fe", "Pueyrredón",
]


def escena_segment(rng: random.Random) -> list[tuple[str, str]]:
    # Un fragmento de texto de la escena, etiquetado como O.
    tipo = rng.random()
    if tipo < 0.45:  # palabras sueltas
        tokens = rng.sample(PALABRAS_DE_ESCENA, k=rng.randint(1, 4))
    elif tipo < 0.65:  # un título de libro, revista o cartel
        tokens = rng.sample(TITULO_DE_ESCENA, k=rng.randint(2, 4))
    elif tipo < 0.80:  # una dirección
        tokens = [rng.choice(CALLES)] + tokenize(rng.choice(NOMBRES_CALLE))
        tokens.append(str(rng.randint(100, 9999)))
        if rng.random() < 0.4:
            tokens += ["Piso", str(rng.randint(1, 15))]
    else:  # horarios, fechas y números sueltos
        tokens = rng.choice([
            [f"{rng.randint(7, 22)}:{rng.choice(['00', '15', '30', '45'])}"],
            [f"{rng.randint(1, 28)}/{rng.choice(MESES)}"],
            ["N°", str(rng.randint(1, 500))],
            [str(rng.randint(1, 99))],
        ])
    # La forma varía como en una foto real: mayúsculas, título o minúsculas.
    forma = rng.random()
    if forma < 0.35:
        tokens = [t.upper() for t in tokens]
    elif forma < 0.6:
        tokens = [t[:1].upper() + t[1:] for t in tokens]
    return o_seg(tokens)


def con_ruido_de_escena(
    sequence: list[tuple[str, str]], rng: random.Random
) -> list[tuple[str, str]]:
    # Inserta uno o dos fragmentos de escena: casi siempre al comienzo o al final
    # de la lectura (lo que rodea a la caja), a veces en el medio.
    resultado = list(sequence)
    for _ in range(rng.choice([1, 1, 2])):
        lugar = rng.random()
        if lugar < 0.45:
            pos = 0
        elif lugar < 0.8:
            pos = len(resultado)
        else:
            pos = rng.randint(0, len(resultado))
        resultado[pos:pos] = escena_segment(rng)
    return resultado


# Armado de secuencias

def build_sequence(
    row: dict,
    rng: random.Random,
    p_corrupt: float = P_CORRUPT,
    p_split: float = P_SPLIT,
    p_merge: float = P_MERGE,
) -> list[tuple[str, str]]:
    # Arma una secuencia tipo-caja: entidades + ruido en orden semi-realista.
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
    # Partición determinística train/test por medicamento (siempre la misma).
    with open(MASTER, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if norm(r["principio_activo"]) != "accesorio"]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    n_test = int(len(rows) * TEST_FRACTION)
    return rows[n_test:], rows[:n_test]  # train, test


def main(out_dir: Path = OUT_DIR, gaz_dir: Path = GAZ_DIR, p_escena: float = 0.0) -> None:
    # Con p_escena > 0, esa fracción de las secuencias de entrenamiento lleva
    # ruido de escena, y se escribe además test_escena.conll (el test con ruido
    # en todas sus secuencias). El ruido sale de un generador aparte que se
    # aplica DESPUÉS de armar cada secuencia: el resto de los datos es idéntico
    # al de p_escena = 0, de modo que la única diferencia entre los dos
    # conjuntos es el ruido de escena.
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, test_rows = load_split()
    rng = random.Random(SEED)
    rng_escena = random.Random(SEED + 1)

    # Train: se conserva el orden por medicamento y se registra el grupo de cada
    # secuencia para poder hacer validación cruzada agrupada por medicamento.
    train_seqs, groups = [], []
    for med_idx, row in enumerate(train_rows):
        for _ in range(SEQS_PER_RECORD):
            seq = build_sequence(row, rng)
            if p_escena and rng_escena.random() < p_escena:
                seq = con_ruido_de_escena(seq, rng_escena)
            train_seqs.append(seq)
            groups.append(med_idx)
    write_conll(out_dir / "train.conll", train_seqs)
    (out_dir / "train_groups.txt").write_text("\n".join(map(str, groups)), "utf-8")

    test_seqs = [
        build_sequence(row, rng)
        for row in test_rows
        for _ in range(SEQS_PER_RECORD)
    ]
    write_conll(out_dir / "test.conll", test_seqs)
    if p_escena:
        rng_test_escena = random.Random(SEED + 2)
        write_conll(
            out_dir / "test_escena.conll",
            [con_ruido_de_escena(seq, rng_test_escena) for seq in test_seqs],
        )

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
        write_conll(out_dir / f"test_ruido_{int(level * 100):02d}.conll", seqs)

    # Gazetteers: solo con medicamentos de train para no filtrar información
    # del test (el modelo debe generalizar a medicamentos no vistos).
    marcas = {norm(t) for r in train_rows for t in tokenize(r["nombre_comercial"])}
    drogas = {
        norm(t)
        for r in train_rows
        for mention in droga_mentions(r)
        for t in tokenize(mention)
    }
    gaz_dir.mkdir(parents=True, exist_ok=True)
    (gaz_dir / "gazetteer_marcas.txt").write_text("\n".join(sorted(marcas)), "utf-8")
    (gaz_dir / "gazetteer_drogas.txt").write_text("\n".join(sorted(drogas)), "utf-8")

    print(f"Medicamentos: {len(train_rows)} train / {len(test_rows)} test")
    print(f"Secuencias:   {len(train_seqs)} train / {len(test_seqs)} test")
    print(f"Variantes de ruido para robustez: {[f'{int(l*100)}%' for l in NOISE_LEVELS]}")
    print(f"Gazetteers:   {len(marcas)} tokens de marca, {len(drogas)} tokens de droga")
    tokens = sum(len(s) for s in train_seqs)
    print(f"Tokens de entrenamiento: {tokens}")


if __name__ == "__main__":
    main()
