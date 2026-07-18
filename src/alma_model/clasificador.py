"""Corrector post-OCR v3: clasificador aprendido sobre vocabulario cerrado.

Reemplaza al enfoque generativo (seq2seq, ver corrector.py): en lugar de ESCRIBIR
la palabra corregida letra por letra (donde puede inventar), el modelo RECONOCE
cuál de las palabras válidas del dataset maestro es la que llegó dañada del OCR.

- Entrada: la palabra tal como la leyó el OCR ("T4FIR0L").
- Salida: una de las ~4.000 palabras válidas (marcas y principios activos) con su
  probabilidad softmax como confianza.
- Por construcción NO puede alucinar: solo emite palabras que existen.

Sigue siendo 100% aprendizaje: el encoder de caracteres aprende los patrones de
error del OCR con los mismos pares corrompidos del enfoque anterior.

Trade-off aceptado: un medicamento nuevo requiere re-entrenar (el alcance de la
tesis excluye medicamentos comercializados después del inicio del proyecto).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from alma_model.corrector import CharVocab, MAX_LEN

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Datos: muestras (palabra corrompida, índice de clase)
# ---------------------------------------------------------------------------

class MuestrasDataset(torch.utils.data.Dataset):
    def __init__(self, muestras: list[tuple[str, int]], vocab: CharVocab):
        self.muestras = muestras
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.muestras)

    def __getitem__(self, i: int):
        palabra, clase = self.muestras[i]
        return self.vocab.encode(palabra), clase


def collate_clf(batch):
    seqs, clases = zip(*batch)
    n = max(len(s) for s in seqs)
    src = torch.tensor([s + [CharVocab.PAD] * (n - len(s)) for s in seqs])
    return src, torch.tensor(clases)


# ---------------------------------------------------------------------------
# Modelo: encoder BiGRU de caracteres + softmax sobre el vocabulario
# ---------------------------------------------------------------------------

class ClasificadorLexico(nn.Module):
    def __init__(self, n_chars: int, n_clases: int, emb: int = 64, hidden: int = 256):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb, padding_idx=CharVocab.PAD)
        self.encoder = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_clases)

    def forward(self, src):
        # packed para que el padding no influya en el estado final
        lens = (src != CharVocab.PAD).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(src), lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.encoder(packed)
        return self.out(torch.cat([h[0], h[1]], dim=-1))


def _norm_clase(texto: str) -> str:
    import unicodedata

    return "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )


@torch.no_grad()
def clasificar_batch(
    model: ClasificadorLexico,
    vocab: CharVocab,
    clases: list[str],
    palabras: list[str],
    device: str = "cpu",
    batch_size: int = 512,
    agrupar_equivalentes: bool = False,
) -> list[tuple[str, float]]:
    """Clasifica un lote de palabras dañadas. Devuelve (palabra_reconocida, confianza).

    La confianza es la probabilidad softmax de la clase elegida.

    Con `agrupar_equivalentes`, las clases que son la misma palabra en distinta
    capitalización o acentuación ("diclofenac" droga / "DICLOFENAC" palabra de
    marca) suman sus probabilidades: una entrada como "Diclofenac" repartía la
    masa entre ambas y ninguna llegaba al umbral, aunque la palabra es una sola.
    """
    model.eval()

    grupo_de = None
    if agrupar_equivalentes:
        grupos: dict[str, int] = {}
        indices = []
        for clase in clases:
            indices.append(grupos.setdefault(_norm_clase(clase), len(grupos)))
        grupo_de = torch.tensor(indices, device=device)
        n_grupos = len(grupos)

    resultados = []
    for i in range(0, len(palabras), batch_size):
        lote = palabras[i : i + batch_size]
        seqs = [vocab.encode(p) or [CharVocab.UNK] for p in lote]
        n = max(len(s) for s in seqs)
        src = torch.tensor(
            [s + [CharVocab.PAD] * (n - len(s)) for s in seqs], device=device
        )
        probs = torch.softmax(model(src), dim=-1)
        if grupo_de is None:
            conf, idx = probs.max(dim=-1)
        else:
            suma = torch.zeros(probs.size(0), n_grupos, device=device)
            suma.index_add_(1, grupo_de, probs)
            conf, mejor_grupo = suma.max(dim=-1)
            # Dentro del grupo ganador, la clase individual más probable
            en_grupo = grupo_de.unsqueeze(0) == mejor_grupo.unsqueeze(1)
            idx = (probs * en_grupo).argmax(dim=-1)
        resultados += [
            (clases[j], float(c)) for j, c in zip(idx.tolist(), conf.tolist())
        ]
    return resultados


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------

def guardar_clf(
    model: ClasificadorLexico, vocab: CharVocab, clases: list[str], dir_path: Path
) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dir_path / "clasificador.pt")
    vocab.save(dir_path / "vocab.json")
    (dir_path / "clases.json").write_text(json.dumps(clases, ensure_ascii=False), "utf-8")
    config = {"emb": model.emb.embedding_dim, "hidden": model.encoder.hidden_size}
    (dir_path / "config.json").write_text(json.dumps(config), "utf-8")


def cargar_clf(dir_path: Path, device: str = "cpu"):
    vocab = CharVocab.load(dir_path / "vocab.json")
    clases = json.loads((dir_path / "clases.json").read_text("utf-8"))
    config = json.loads((dir_path / "config.json").read_text("utf-8"))
    model = ClasificadorLexico(len(vocab), len(clases), **config)
    model.load_state_dict(torch.load(dir_path / "clasificador.pt", map_location=device))
    model.to(device)
    return model, vocab, clases
