# Generador v2 de cajas sintéticas: forma de la marca y errores de lectura calibrados con EasyOCR.

from __future__ import annotations

import ast
import json
import random
from pathlib import Path

from alma_model import generate_training_data as G

OUT_DIR = G.ROOT / "data" / "entrenamiento_v2"
CONFUSIONES = G.ROOT / "data" / "resultados" / "resultados_confusiones_ocr.json"

SEED = 4242
SEQS_PER_RECORD = 12
# En las fotos reales, 43 de 253 palabras tenían algún error de lectura (notebook 10).
P_CORRUPT = 0.17
# Forma de la marca en las fotos de desarrollo: 32 título, 22 mayúsculas y 3 minúsculas.
FORMA_MARCA = (("titulo", 0.56), ("mayus", 0.39), ("minus", 0.05))
# Un tercio de las palabras largas leídas no existen: letra chica mal leída.
GARABATOS_POR_CAJA = (3, 12)

VOCALES = "aeiou"
CONSONANTES = "lnrstcmdvpbgh"


def _tabla(nombre: str) -> list[tuple[str, int]]:
    datos = json.loads(CONFUSIONES.read_text("utf-8"))
    valor = datos[nombre]
    if isinstance(valor, str):
        valor = ast.literal_eval(valor)
    return list(valor.items())


SUSTITUCIONES = _tabla("sustituciones")
INSERCIONES = _tabla("inserciones")
PERDIDAS = _tabla("perdidas")


def _elegir(tabla: list[tuple[str, int]], rng: random.Random) -> str:
    return rng.choices([k for k, _ in tabla], weights=[n for _, n in tabla], k=1)[0]


def corromper_palabra(palabra: str, rng: random.Random) -> str:
    # Errores como los de EasyOCR: letra por letra, letras de más o de menos, nunca letras por números.
    letras = list(palabra)
    modo = rng.random()
    if modo < 0.40:
        posibles = [(i, d) for i, c in enumerate(letras)
                    for o, d in (par.split("->") for par, _ in SUSTITUCIONES)
                    if c.lower() == o]
        if posibles:
            i, destino = rng.choice(posibles)
            letras[i] = destino.upper() if letras[i].isupper() else destino
            return "".join(letras)
        modo = 0.5
    if modo < 0.75:
        letra = _elegir(INSERCIONES, rng)
        if palabra.isupper():
            letra = letra.upper()
        letras.insert(rng.randint(1, len(letras)), letra)
        return "".join(letras)
    if modo < 0.95 and len(letras) > 3:
        perdibles = [i for i, c in enumerate(letras) if c.lower() in dict(PERDIDAS)]
        i = rng.choice(perdibles) if perdibles else rng.randrange(len(letras))
        del letras[i]
        return "".join(letras)
    return G.strip_accents(palabra)


def corromper_secuencia(pares, rng: random.Random):
    salida = [(corromper_palabra(t, rng) if rng.random() < P_CORRUPT and len(t) > 2 else t, e)
              for t, e in pares]
    return G.corrupt_sequence(salida, rng, p_corrupt=0.0)


def segmento_marca(fila: dict, rng: random.Random):
    tokens = [t for t, _ in G.marca_segment(fila, random.Random(rng.random()))]
    forma = rng.choices([f for f, _ in FORMA_MARCA], weights=[p for _, p in FORMA_MARCA])[0]
    if forma == "titulo":
        tokens = [t[:1].upper() + t[1:].lower() for t in tokens]
    elif forma == "mayus":
        tokens = [t.upper() for t in tokens]
    else:
        tokens = [t.lower() for t in tokens]
    return G.bio(tokens, "MARCA")


def garabato(rng: random.Random) -> str:
    # Palabra inventada como las que salen de letra chica mal leída.
    largo = rng.randint(4, 9)
    letras = []
    for i in range(largo):
        letras.append(rng.choice(VOCALES if i % 2 else CONSONANTES + VOCALES))
        if rng.random() < 0.12:
            letras.append(letras[-1])
    palabra = "".join(letras)
    forma = rng.random()
    if forma < 0.5:
        return palabra.capitalize()
    return palabra.upper() if forma < 0.6 else palabra


def segmentos_garabato(rng: random.Random):
    total = rng.randint(*GARABATOS_POR_CAJA)
    segmentos = []
    while total > 0:
        n = min(total, rng.randint(1, 4))
        segmentos.append(G.o_seg([garabato(rng) for _ in range(n)]))
        total -= n
    return segmentos


def armar_caja(fila: dict, rng: random.Random):
    segmentos = [(0.10 + rng.uniform(0, 0.15), segmento_marca(fila, rng))]
    if rng.random() < 0.35:
        segmentos.append((rng.uniform(0.5, 1.0), segmento_marca(fila, rng)))
    dosis = G.dosis_segment(fila, rng)
    if dosis:
        segmentos.append((0.20 + rng.uniform(0, 0.25), dosis))
    if rng.random() > 0.08:
        for seg in G.droga_segments(fila, rng):
            segmentos.append((0.30 + rng.uniform(0, 0.25), seg))
    if rng.random() < 0.4:
        formula = G.formula_segment(fila, rng)
        if formula:
            segmentos.append((rng.uniform(0.5, 1.0), formula))
    for seg in G.noise_segments(fila, rng):
        segmentos.append((rng.uniform(0, 1), seg))
    for seg in segmentos_garabato(rng):
        segmentos.append((rng.uniform(0, 1), seg))
    segmentos.sort(key=lambda s: s[0])
    secuencia = [par for _, seg in segmentos for par in seg]
    return corromper_secuencia(secuencia, rng)


def generar(out_dir: Path = OUT_DIR, por_medicamento: int = SEQS_PER_RECORD) -> tuple[int, int]:
    # Misma partición por medicamento que el generador original.
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, test_rows = G.load_split()
    rng = random.Random(SEED)
    train = [armar_caja(f, rng) for f in train_rows for _ in range(por_medicamento)]
    test = [armar_caja(f, rng) for f in test_rows for _ in range(max(1, por_medicamento // 4))]
    G.write_conll(out_dir / "train.conll", train)
    G.write_conll(out_dir / "test.conll", test)
    return len(train), len(test)


if __name__ == "__main__":
    n_train, n_test = generar()
    print(f"{n_train} secuencias de entrenamiento y {n_test} de prueba en {OUT_DIR}")
