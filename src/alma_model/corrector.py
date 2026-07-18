"""Corrector post-OCR aprendido: seq2seq a nivel de caracteres.

El OCR devuelve palabras dañadas ("T4FIR0L", "Paracetam0l"). Este módulo define
un modelo encoder-decoder con atención que APRENDE los patrones de error del OCR
y reconstruye la forma limpia de la palabra, sin reglas de comparación manuales.

Se entrena con pares (palabra corrompida -> palabra limpia) generados a partir
del vocabulario de marcas y principios activos del dataset maestro, usando el
mismo simulador de errores de OCR que el resto del proyecto.

Seguridad: el decoder devuelve una CONFIANZA (media geométrica de las
probabilidades de cada carácter emitido). El pipeline usa esa confianza para
decidir si acepta la corrección o dispara la alerta de relectura.

IMPORTANTE: este corrector se aplica únicamente a MARCA y DROGA. La DOSIS nunca
se corrige con un modelo generativo (riesgo de alucinar un número): ver
normalizar_dosis(), que solo aplica sustituciones determinísticas seguras.
"""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data" / "maestro" / "medicamentos_master.csv"

MAX_LEN = 24  # caracteres por palabra (entrada y salida)

# Se reutilizan las confusiones de caracteres del generador de datos
from alma_model.generate_training_data import OCR_CONFUSIONS, corrupt_token  # noqa: E402


# ---------------------------------------------------------------------------
# Vocabulario de caracteres
# ---------------------------------------------------------------------------

class CharVocab:
    PAD, SOS, EOS, UNK = 0, 1, 2, 3

    def __init__(self, chars: list[str]):
        self.itos = ["<pad>", "<sos>", "<eos>", "<unk>"] + sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, word: str) -> list[int]:
        return [self.stoi.get(c, self.UNK) for c in word[:MAX_LEN]]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i > self.UNK)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.itos, ensure_ascii=False), "utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharVocab":
        vocab = cls([])
        vocab.itos = json.loads(path.read_text("utf-8"))
        vocab.stoi = {c: i for i, c in enumerate(vocab.itos)}
        return vocab


# ---------------------------------------------------------------------------
# Datos de entrenamiento: pares (corrupta, limpia)
# ---------------------------------------------------------------------------

def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def cargar_vocabulario_palabras() -> list[str]:
    """Todas las palabras de marcas y principios activos del dataset maestro."""
    palabras = set()
    with open(MASTER, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["principio_activo"].strip().lower() == "accesorio":
                continue
            for token in row["nombre_comercial"].split():
                token = token.strip("()[]{},.;:")  # puntuación de borde no es parte de la palabra
                if len(token) >= 3 and not token.isdigit():
                    palabras.add(token.upper())
            for mention in re.split(r"\s*\+\s*", row["principio_activo"]):
                for token in mention.split():
                    token = token.strip("()[]{},.;:")
                    if len(token) >= 3 and not token.isdigit():
                        palabras.add(token.lower())
    return sorted(palabras)


def corrupt_word(word: str, rng: random.Random, k: int) -> str:
    """Aplica k corrupciones de OCR sucesivas a una palabra."""
    for _ in range(k):
        word = corrupt_token(word, rng)
    return word


def generar_pares(
    palabras: list[str], rng: random.Random, variantes: int = 25
) -> list[tuple[str, str]]:
    """Pares (corrupta, limpia). ~35-40% resultan pares identidad: el modelo debe
    aprender a NO tocar las palabras que llegan sanas (la v1, con ~20%, rompía el
    12% de las palabras que llegaban intactas por sobre-corrección).

    El peso de k=0 es 25 porque algunas corrupciones no alteran la palabra
    (quitar tildes donde no hay, minúscula sobre minúscula), lo que suma ~13%
    de identidad adicional."""
    pares = []
    for palabra in palabras:
        for _ in range(variantes):
            k = rng.choices([0, 1, 2, 3], weights=[25, 45, 20, 10])[0]
            sucia = corrupt_word(palabra, rng, k) if k else palabra
            if sucia:
                pares.append((sucia, palabra))
    rng.shuffle(pares)
    return pares


class ParesDataset(torch.utils.data.Dataset):
    def __init__(self, pares: list[tuple[str, str]], vocab: CharVocab):
        self.pares = pares
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.pares)

    def __getitem__(self, i: int):
        sucia, limpia = self.pares[i]
        src = self.vocab.encode(sucia)
        tgt = self.vocab.encode(limpia)
        return src, [CharVocab.SOS] + tgt, tgt + [CharVocab.EOS]


def collate(batch):
    """Padding dinámico por batch."""
    def pad(seqs):
        n = max(len(s) for s in seqs)
        return torch.tensor([s + [CharVocab.PAD] * (n - len(s)) for s in seqs])

    src, tgt_in, tgt_out = zip(*batch)
    return pad(src), pad(tgt_in), pad(tgt_out)


# ---------------------------------------------------------------------------
# Modelo: encoder-decoder GRU con atención
# ---------------------------------------------------------------------------

class CorrectorSeq2Seq(nn.Module):
    def __init__(self, n_chars: int, emb: int = 64, hidden: int = 256):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=CharVocab.PAD)
        self.encoder = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hidden, hidden)
        self.decoder = nn.GRU(emb + 2 * hidden, hidden, batch_first=True)
        self.attn_query = nn.Linear(hidden, 2 * hidden)
        self.out = nn.Linear(hidden + 2 * hidden, n_chars)

    def encode(self, src):
        enc_out, h = self.encoder(self.emb(src))          # B×S×2H
        h0 = torch.tanh(self.bridge(torch.cat([h[0], h[1]], -1))).unsqueeze(0)
        mask = src == CharVocab.PAD                        # B×S
        return enc_out, h0, mask

    def decode_step(self, char_ids, hidden, enc_out, mask):
        """Un paso de decodificación con atención (dot-product)."""
        q = self.attn_query(hidden[-1]).unsqueeze(2)       # B×2H×1
        scores = torch.bmm(enc_out, q).squeeze(-1)         # B×S
        scores = scores.masked_fill(mask, -1e9)
        alpha = torch.softmax(scores, -1).unsqueeze(1)     # B×1×S
        ctx = torch.bmm(alpha, enc_out).squeeze(1)         # B×2H
        inp = torch.cat([self.emb(char_ids), ctx], -1).unsqueeze(1)
        dec_out, hidden = self.decoder(inp, hidden)
        logits = self.out(torch.cat([dec_out.squeeze(1), ctx], -1))
        return logits, hidden

    def forward(self, src, tgt_in):
        """Entrenamiento con teacher forcing."""
        enc_out, hidden, mask = self.encode(src)
        logits = []
        for t in range(tgt_in.size(1)):
            step_logits, hidden = self.decode_step(tgt_in[:, t], hidden, enc_out, mask)
            logits.append(step_logits)
        return torch.stack(logits, 1)                      # B×T×V


@torch.no_grad()
def corregir_batch(
    model: CorrectorSeq2Seq,
    vocab: CharVocab,
    palabras: list[str],
    device: str = "cpu",
    max_len: int = MAX_LEN,
) -> list[tuple[str, float]]:
    """Corrige un lote de palabras. Devuelve (palabra_corregida, confianza).

    La confianza es la media geométrica de las probabilidades de cada carácter
    emitido: 1.0 = el modelo está seguro de cada letra que escribió.
    """
    model.eval()
    src = torch.tensor(
        [vocab.encode(p) + [CharVocab.PAD] * (max_len - len(vocab.encode(p))) for p in palabras],
        device=device,
    )
    enc_out, hidden, mask = model.encode(src)
    B = src.size(0)
    chars = torch.full((B,), CharVocab.SOS, dtype=torch.long, device=device)
    terminado = torch.zeros(B, dtype=torch.bool, device=device)
    salidas: list[list[int]] = [[] for _ in range(B)]
    log_probs = torch.zeros(B, device=device)
    n_emitidos = torch.zeros(B, device=device)

    for _ in range(max_len):
        logits, hidden = model.decode_step(chars, hidden, enc_out, mask)
        probs = torch.softmax(logits, -1)
        chars = probs.argmax(-1)
        p_elegida = probs.gather(1, chars.unsqueeze(1)).squeeze(1)
        activo = ~terminado
        log_probs[activo] += torch.log(p_elegida[activo] + 1e-9)
        n_emitidos[activo] += 1
        for b in range(B):
            if not terminado[b] and chars[b].item() != CharVocab.EOS:
                salidas[b].append(chars[b].item())
        terminado |= chars == CharVocab.EOS
        if terminado.all():
            break

    confianzas = torch.exp(log_probs / n_emitidos.clamp(min=1)).tolist()
    return [(vocab.decode(ids), conf) for ids, conf in zip(salidas, confianzas)]


# ---------------------------------------------------------------------------
# Seguridad: verificación contra el léxico (búsqueda exacta, sí/no)
# ---------------------------------------------------------------------------

def cargar_lexico() -> set[str]:
    """Léxico de palabras válidas: todas las palabras de marcas y principios
    activos del dataset maestro, normalizadas (mayúsculas, sin acentos).

    NO es fuzzy matching: es una verificación binaria. Si la palabra que emitió
    el corrector no existe en el léxico, el corrector inventó algo -> se descarta
    la lectura y la app pide una nueva captura.
    """
    return {strip_accents(p).upper() for p in cargar_vocabulario_palabras()}


def en_lexico(palabra: str, lexico: set[str]) -> bool:
    return strip_accents(palabra).upper() in lexico


# ---------------------------------------------------------------------------
# Seguridad: la dosis NUNCA pasa por el modelo generativo
# ---------------------------------------------------------------------------

# Sustituciones seguras solo en contexto numérico (un modelo que "adivina" una
# dosis es un riesgo sanitario; una regla determinística no puede alucinar).
SUSTITUCIONES_DOSIS = {"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"}
DOSIS_VALIDA = re.compile(
    r"^\d+([.,]\d+)?(/\d+([.,]\d+)?)*\s*(mg|mcg|µg|ug|g|ml|ui|u\.?i\.?|%)(/(\d+([.,]\d+)?\s*)?ml)?$",
    re.IGNORECASE,
)


def normalizar_dosis(texto: str) -> tuple[str | None, bool]:
    """Normaliza una dosis con reglas determinísticas y la valida.

    Devuelve (dosis_normalizada, es_confiable). Si la dosis no valida contra el
    patrón, devuelve (None, False): el pipeline debe pedir una nueva captura en
    lugar de arriesgar un número incorrecto.
    """
    tokens = []
    for token in texto.split():
        if any(c.isdigit() for c in token):
            token = "".join(SUSTITUCIONES_DOSIS.get(c, c) for c in token)
        tokens.append(token)
    normalizada = " ".join(tokens)
    if DOSIS_VALIDA.match(normalizada.replace(" ", "")):
        return normalizada, True
    return None, False


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------

def guardar(model: CorrectorSeq2Seq, vocab: CharVocab, dir_path: Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dir_path / "corrector.pt")
    vocab.save(dir_path / "vocab.json")


def cargar(dir_path: Path, device: str = "cpu") -> tuple[CorrectorSeq2Seq, CharVocab]:
    vocab = CharVocab.load(dir_path / "vocab.json")
    model = CorrectorSeq2Seq(len(vocab))
    model.load_state_dict(torch.load(dir_path / "corrector.pt", map_location=device))
    model.to(device)
    return model, vocab
