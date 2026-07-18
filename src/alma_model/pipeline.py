"""Pipeline de inferencia de ALMA: del texto OCR a la identificación del medicamento.

Encadena todos los componentes entrenados:

1. **CRF** (models/crf_medicamentos.joblib): etiqueta cada token del texto OCR como
   MARCA, DROGA, DOSIS u O (ruido), con su probabilidad marginal como confianza.
2. **Clasificador de léxico** (models/clasificador_lexico/): reconoce cada palabra
   de marca/droga dañada por el OCR contra el vocabulario cerrado del maestro.
3. **Reglas de dosis** (normalizar_dosis): la dosis nunca pasa por un modelo;
   solo normalización determinística + validación de patrón.
4. **Reglas de seguridad semántica** (agregadas tras detectar con una foto real
   que un "3%" leído del diseño de la caja pasaba todas las defensas con
   formato válido):
   - Coherencia: la dosis solo se informa si la marca o la droga también fueron
     aceptadas — una dosis huérfana es inútil y riesgosa.
   - Validación cruzada contra el maestro: la dosis leída debe EXISTIR entre
     las dosis registradas (ANMAT/PAMI) para la marca o droga identificada
     (búsqueda exacta sí/no, sin similitud).
5. **Decisión**: cada campo se acepta solo si su confianza supera el umbral
   (default 0.70). Si un campo falla, se agrega una alerta para que la app pida
   una nueva captura de ese dato.

Uso programático:
    from alma_model.pipeline import identificar
    resultado = identificar("TAFIROL Paracetamol 500 mg Lote A1234 ...")

Uso rápido por consola (desde la raíz del repo):
    PYTHONPATH=src .venv/bin/python -m alma_model.pipeline "TAFIROL Paracetam0l 500 mg"
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from alma_model.clasificador import cargar_clf, clasificar_batch
from alma_model.corrector import normalizar_dosis
from alma_model.features import load_gazetteers, sequence_features

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
MASTER = ROOT / "data" / "maestro" / "medicamentos_master.csv"

UMBRAL_DEFAULT = 0.70

_cache: dict = {}


def _norm(texto: str) -> str:
    texto = "".join(
        c for c in unicodedata.normalize("NFD", texto.lower())
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", texto.replace(",", ".")).strip()


def _norm_dosis(texto: str) -> str:
    return _norm(texto).replace(" ", "")


def _modelos():
    """Carga perezosa de los modelos entrenados (una sola vez por proceso)."""
    if not _cache:
        _cache["crf"] = joblib.load(MODELS / "crf_medicamentos.joblib")
        _cache["clf"], _cache["vocab"], _cache["clases"] = cargar_clf(
            MODELS / "clasificador_lexico"
        )
        _cache["gazetteers"] = load_gazetteers()

        # Índice para la validación cruzada de dosis: qué dosis existen en el
        # maestro para cada palabra de marca y cada principio activo.
        dosis_por_marca: dict[str, set] = defaultdict(set)
        dosis_por_droga: dict[str, set] = defaultdict(set)
        with open(MASTER, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row["dosis"]:
                    continue
                dosis = _norm_dosis(row["dosis"])
                for palabra in row["nombre_comercial"].split():
                    palabra = palabra.strip("()[]{},.;:")
                    if len(palabra) >= 3 and not palabra.isdigit():
                        dosis_por_marca[_norm(palabra)].add(dosis)
                for mencion in re.split(r"\s*\+\s*", row["principio_activo"]):
                    if mencion.strip():
                        dosis_por_droga[_norm(mencion)].add(dosis)
        _cache["dosis_por_marca"] = dict(dosis_por_marca)
        _cache["dosis_por_droga"] = dict(dosis_por_droga)
    return _cache


@dataclass
class Campo:
    """Un campo identificado (marca, droga o dosis) con su trazabilidad."""

    valor: str | None  # el valor final a verbalizar (None si no es confiable)
    confianza: float
    texto_ocr: str  # lo que el OCR leyó originalmente


@dataclass
class Identificacion:
    marca: Campo | None = None
    droga: Campo | None = None
    dosis: Campo | None = None
    alertas: list[str] = field(default_factory=list)

    @property
    def confiable(self) -> bool:
        return not self.alertas


def _extraer_entidades(tokens: list[str], etiquetas: list[str], marginales) -> dict:
    """Agrupa tokens BIO contiguos en entidades con su confianza CRF.

    La confianza de una entidad es el MÍNIMO de las marginales de sus tokens
    (criterio conservador: la entidad vale lo que vale su token más dudoso).
    """
    entidades: dict[str, list[tuple[list[str], float]]] = {
        "MARCA": [], "DROGA": [], "DOSIS": []
    }
    actual, tipo, confs = [], None, []
    for i, (token, etiqueta) in enumerate(zip(tokens, etiquetas)):
        prob = marginales[i][etiqueta]
        if etiqueta.startswith("B-"):
            if actual:
                entidades[tipo].append((actual, min(confs)))
            actual, tipo, confs = [token], etiqueta[2:], [prob]
        elif etiqueta.startswith("I-") and tipo == etiqueta[2:]:
            actual.append(token)
            confs.append(prob)
        else:
            if actual:
                entidades[tipo].append((actual, min(confs)))
            actual, tipo, confs = [], None, []
    if actual:
        entidades[tipo].append((actual, min(confs)))
    return entidades


def _reconocer_palabras(palabras: list[str], device: str = "cpu") -> tuple[str, float]:
    """Pasa las palabras de una entidad por el clasificador de léxico.

    Las palabras cortas o numéricas (que no están en el léxico por diseño) se
    conservan tal cual. La confianza es el mínimo de las clasificadas.
    """
    m = _modelos()
    a_clasificar = [p for p in palabras if len(p) >= 3 and not p.isdigit()]
    if not a_clasificar:
        return " ".join(palabras), 1.0
    reconocidas = clasificar_batch(m["clf"], m["vocab"], m["clases"], a_clasificar, device)
    resultado, confs, it = [], [], iter(reconocidas)
    for p in palabras:
        if len(p) >= 3 and not p.isdigit():
            palabra, conf = next(it)
            resultado.append(palabra)
            confs.append(conf)
        else:
            resultado.append(p)
    return " ".join(resultado), min(confs)


def identificar(texto_ocr: str, umbral: float = UMBRAL_DEFAULT) -> Identificacion:
    """Identifica marca, droga y dosis a partir del texto crudo del OCR."""
    m = _modelos()
    tokens = texto_ocr.split()
    resultado = Identificacion()
    if not tokens:
        resultado.alertas.append("No se recibió texto para analizar")
        return resultado

    marcas_gaz, drogas_gaz = m["gazetteers"]
    features = sequence_features(tokens, marcas_gaz, drogas_gaz)
    etiquetas = m["crf"].predict_single(features)
    marginales = m["crf"].predict_marginals_single(features)
    entidades = _extraer_entidades(tokens, etiquetas, marginales)

    # MARCA y DROGA: mejor entidad por confianza CRF -> clasificador de léxico.
    # Confianza final conservadora: mínimo entre la del CRF y la del clasificador.
    for campo, nombre in (("MARCA", "marca"), ("DROGA", "droga")):
        if not entidades[campo]:
            resultado.alertas.append(f"No se encontró {nombre} en el texto")
            continue
        palabras, conf_crf = max(entidades[campo], key=lambda e: e[1])
        texto_original = " ".join(palabras)
        valor, conf_clf = _reconocer_palabras(palabras)
        confianza = min(conf_crf, conf_clf)
        if confianza >= umbral:
            setattr(resultado, nombre, Campo(valor, confianza, texto_original))
        else:
            setattr(resultado, nombre, Campo(None, confianza, texto_original))
            resultado.alertas.append(
                f"No se pudo leer la {nombre} con claridad, volvé a intentar"
            )

    # DOSIS: nunca pasa por un modelo generativo ni clasificador.
    if not entidades["DOSIS"]:
        resultado.alertas.append("No se encontró la dosis en el texto")
    else:
        palabras, conf_crf = max(entidades["DOSIS"], key=lambda e: e[1])
        texto_original = " ".join(palabras)
        dosis, valida = normalizar_dosis(texto_original)
        if valida and conf_crf >= umbral:
            valida, motivo = _validar_dosis_semantica(resultado, dosis)
        else:
            motivo = "No se pudo leer la dosis con claridad, volvé a intentar"
        if valida:
            resultado.dosis = Campo(dosis, conf_crf, texto_original)
        else:
            resultado.dosis = Campo(None, conf_crf, texto_original)
            resultado.alertas.append(motivo)

    return resultado


def _validar_dosis_semantica(resultado: Identificacion, dosis: str) -> tuple[bool, str]:
    """Reglas de seguridad semántica sobre una dosis bien formada.

    1. Coherencia: sin marca ni droga aceptadas, la dosis no se informa.
    2. Validación cruzada: la dosis debe existir en el maestro para la marca o
       la droga identificada (membresía exacta, sin similitud). Si el maestro no
       registra ninguna dosis para ese medicamento, se rechaza por prudencia:
       no poder verificar equivale a no verificar.
    """
    m = _modelos()
    marca_ok = resultado.marca is not None and resultado.marca.valor is not None
    droga_ok = resultado.droga is not None and resultado.droga.valor is not None
    if not marca_ok and not droga_ok:
        return False, (
            "Se leyó una dosis pero no la marca ni la droga; volvé a intentar"
        )

    conocidas: set[str] = set()
    if marca_ok:
        for palabra in resultado.marca.valor.split():
            conocidas |= m["dosis_por_marca"].get(_norm(palabra), set())
    if droga_ok:
        conocidas |= m["dosis_por_droga"].get(_norm(resultado.droga.valor), set())

    if _norm_dosis(dosis) in conocidas:
        return True, ""
    return False, (
        "La dosis leída no coincide con las registradas para este medicamento, "
        "volvé a intentar"
    )


def _demo(texto: str, umbral: float = UMBRAL_DEFAULT) -> None:
    r = identificar(texto, umbral)
    print(f"Texto OCR: {texto}")
    for nombre in ("marca", "droga", "dosis"):
        campo: Campo | None = getattr(r, nombre)
        if campo is None:
            print(f"  {nombre.upper():<6} -")
        elif campo.valor is None:
            print(f"  {nombre.upper():<6} RECHAZADA (conf {campo.confianza:.2f}, OCR: '{campo.texto_ocr}')")
        else:
            print(f"  {nombre.upper():<6} {campo.valor}  (conf {campo.confianza:.2f}, OCR: '{campo.texto_ocr}')")
    if r.alertas:
        for alerta in r.alertas:
            print(f"  ALERTA: {alerta}")
    else:
        print("  Lectura completa y confiable")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        _demo(" ".join(sys.argv[1:]))
    else:
        _demo("TAFIROL Paracetam0l 500 mg comp.x 20 Lote A4521 Vto 08/2027 Industria Argentina Genomma Lab")
