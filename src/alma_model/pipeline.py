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


DOSIS_COMPUESTA_RE = re.compile(r"^(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)+)(mg|mcg|ug|g|ui|%)$")


def _variantes_dosis(dosis: str) -> set[str]:
    """Formas equivalentes de una dosis del maestro para la validación cruzada.

    Una dosis compuesta ("50/4 mg", medicamento con dos principios activos) se
    imprime en la caja como dosis separadas ("Diclofenac 50 mg", "Pridinol
    4 mg"): sus componentes también son dosis válidas del producto. Sigue siendo
    membresía exacta, sobre el conjunto derivado del registro.
    """
    normalizada = _norm_dosis(dosis)
    variantes = {normalizada}
    m = DOSIS_COMPUESTA_RE.match(normalizada)
    if m:
        numeros, unidad = m.groups()
        variantes |= {f"{n}{unidad}" for n in numeros.split("/")}
    return variantes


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
                variantes = _variantes_dosis(row["dosis"])
                for palabra in row["nombre_comercial"].split():
                    palabra = palabra.strip("()[]{},.;:")
                    if len(palabra) >= 3 and not palabra.isdigit():
                        dosis_por_marca[_norm(palabra)] |= variantes
                for mencion in re.split(r"\s*\+\s*", row["principio_activo"]):
                    if mencion.strip():
                        dosis_por_droga[_norm(mencion)] |= variantes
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


# Formas farmacéuticas: aparecen dentro de nombres de marca en el maestro, pero
# solas no identifican ningún medicamento (falla real: "Crema" de una caja de
# MUPAX aceptada como marca).
FORMAS_FARMACEUTICAS = {
    "crema", "polvo", "gel", "jarabe", "comprimido", "comprimidos", "capsula",
    "capsulas", "solucion", "suspension", "gotas", "unguento", "pomada",
    "locion", "aerosol", "spray", "shampoo", "ovulos", "supositorios",
    "inyectable", "oral", "nasal", "forte", "plus", "duo", "pediatrico",
    "blanda", "blandas", "vitamina",  # falla real: "BLANDA"/"VITAMINA" como marca
}

# Laboratorios: el logotipo del fabricante aparece en el envase y el OCR lo puede
# tomar como parte de la marca. Un nombre de laboratorio solo no identifica un
# medicamento (fallas reales: "RAFFO" en Aerotina, "LAZAR" en Mupax,
# "MONTPELLIER" en T4, aceptados como marca).
LABORATORIOS = {
    "raffo", "lazar", "montpellier", "gador", "roemmers", "elea", "bago",
    "casasco", "bernabo", "pfizer", "gsk", "sanofi", "bayer", "richmond",
    "sidus", "denver", "finadiet", "klonal", "microsules", "biosintex", "poen",
    "cassara", "dominguez", "siegfried", "genomma", "pasteur", "baliarda",
    "craveri", "aspen", "temis", "phoenix", "tuteur", "andromaco", "raymos",
    "sandoz", "teva", "adium", "northia", "investi", "fabra", "duncan", "trb",
    "laboratorios", "bernabo", "soubeiran", "chobet", "cassara",
}

# Palabras genéricas del envase que no forman parte de ninguna marca (basura de
# OCR aceptada: "para", "GOTAS para").
PALABRAS_NO_MARCA = {
    "para", "con", "sin", "gota", "uso", "via", "cada", "del", "los", "las",
    "por", "una", "cont", "neto", "contenido",
}

# Sales y modificadores químicos: acompañan al principio activo en el envase
# ("diclofenac sódico") pero no son la droga (falla real: "sódico" solo,
# aceptado como droga en la foto de FABOGESIC PLEN).
SALES_QUIMICAS = {
    "sodico", "sodica", "potasico", "potasica", "calcico", "calcica",
    "clorhidrato", "bromhidrato", "mesilato", "maleato", "sulfato", "fosfato",
    "acetato", "citrato", "tartrato", "succinato", "besilato", "valerato",
    "propionato", "dipropionato", "furoato", "monohidrato", "dihidrato",
    "dihidratado", "anhidro", "anhidra", "micronizado", "micronizada", "base",
}


def _reconocer_entidad(
    palabras: list[str],
    umbral: float,
    excluir: set[str] | None = None,
    device: str = "cpu",
) -> tuple[str | None, float]:
    """Post-filtro + clasificador de léxico sobre las palabras de una entidad.

    Filtro (falla real: "A 3" aceptada como marca con conf 0.96 porque los
    tokens cortos y numéricos esquivaban al clasificador):
    0. Se limpia la puntuación de los bordes de cada token: el OCR pega comillas,
       símbolos ® y puntos al final ("ALERCAS\"", "Reliverán”", "Enantyum®"), lo
       que hundía la confianza del clasificador sobre marcas legibles.
    1. Se descartan tokens sin letras, de menos de 3 caracteres o numéricos
       (basura de OCR: "/", "SS", "600" pegado a la marca).
    2. Cada palabra restante se clasifica contra el léxico; las que no alcanzan
       el umbral se descartan (ej. "sódico" en "Diclofenac sódico": la sal no
       está en el léxico y hundía la entidad completa).
    3. Si ninguna palabra sobrevive, la entidad NO valida contra el vademécum.

    Devuelve (valor reconocido o None, confianza = mínimo de las conservadas).
    """
    m = _modelos()
    limpias = (p.strip("\"'“”®™*.,;:/|()[]{}¡!¿?-_") for p in palabras)
    candidatas = [
        p for p in limpias
        if len(p) >= 3 and any(c.isalpha() for c in p) and not p.isdigit()
    ]
    if not candidatas:
        return None, 0.0
    reconocidas = clasificar_batch(
        m["clf"], m["vocab"], m["clases"], candidatas, device,
        agrupar_equivalentes=True,
    )
    conservadas = [
        (pal, conf)
        for pal, conf in reconocidas
        if conf >= umbral and (excluir is None or _norm(pal) not in excluir)
    ]
    if not conservadas:
        return None, max(conf for _, conf in reconocidas)
    return " ".join(p for p, _ in conservadas), min(c for _, c in conservadas)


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

    # MARCA y DROGA: mejor entidad por confianza CRF -> post-filtro + clasificador.
    # Confianza final conservadora: mínimo entre la del CRF y la del clasificador.
    for campo, nombre in (("MARCA", "marca"), ("DROGA", "droga")):
        if not entidades[campo]:
            resultado.alertas.append(f"No se encontró {nombre} en el texto")
            continue
        palabras, conf_crf = max(entidades[campo], key=lambda e: e[1])
        texto_original = " ".join(palabras)
        if campo == "DROGA":
            excluir = SALES_QUIMICAS
        else:  # MARCA: se descartan laboratorios y palabras genéricas del envase
            excluir = LABORATORIOS | PALABRAS_NO_MARCA
        valor, conf_clf = _reconocer_entidad(palabras, umbral, excluir)
        confianza = min(conf_crf, conf_clf)
        # Una marca compuesta solo por formas farmacéuticas no identifica nada.
        solo_forma = valor is not None and campo == "MARCA" and all(
            _norm(p) in FORMAS_FARMACEUTICAS for p in valor.split()
        )
        if valor is not None and confianza >= umbral and not solo_forma:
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
