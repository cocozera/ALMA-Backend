# Pipeline de inferencia de ALMA: del texto OCR a la identificación del medicamento.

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

# Umbral de confianza por campo. El valor inicial (0.70) se fijó antes de
# disponer de fotos reales; el barrido del notebook 08 sobre las 94 cajas mostró
# que 0.50 gana 9 puntos de cobertura de marca (64% -> 73%) por 1 punto de
# exactitud, y que la curva de la dosis es plana (el umbral no le quita ninguna
# lectura: sus pérdidas son de OCR o de validación). Verificado en aciertos
# absolutos, no en porcentajes, por el tamaño del conjunto de prueba: dev 36 ->
# 41 marcas correctas, test 15 -> 17. Mejora en ambas particiones.
UMBRAL_DEFAULT = 0.50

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
    # Formas equivalentes de una dosis del maestro para la validación cruzada.
    normalizada = _norm_dosis(dosis)
    variantes = {normalizada}
    m = DOSIS_COMPUESTA_RE.match(normalizada)
    if m:
        numeros, unidad = m.groups()
        variantes |= {f"{n}{unidad}" for n in numeros.split("/")}
    return variantes


def _modelos():
    # Carga perezosa de los modelos entrenados (una sola vez por proceso).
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
    # Un campo identificado (marca, droga o dosis) con su trazabilidad.

    valor: str | None  # el valor final a verbalizar (None si no es confiable)
    confianza: float
    texto_ocr: str  # lo que el OCR leyó originalmente
    # ¿El valor pudo contrastarse contra el registro oficial (ANMAT/PAMI)?
    # Marca y droga lo están siempre por construcción: el clasificador de léxico
    # solo puede emitir palabras que existen en el maestro. La dosis puede quedar
    # en False: se leyó bien y es coherente, pero el registro no tiene esa
    # presentación (ver _validar_dosis_semantica).
    verificado: bool = True


@dataclass
class Identificacion:
    marca: Campo | None = None
    droga: Campo | None = None
    dosis: Campo | None = None
    # Falta información: la app debe pedir una nueva captura de ese campo.
    alertas: list[str] = field(default_factory=list)
    # Hay información, pero con reservas: se comunica advirtiendo la limitación.
    # Distinguirlas importa porque piden acciones opuestas al usuario (repetir la
    # foto vs. escuchar el dato con una salvedad).
    advertencias: list[str] = field(default_factory=list)

    @property
    def confiable(self) -> bool:
        # Certeza plena: todo lo leído se verificó contra el registro oficial.
        return not self.alertas and not self.advertencias

    @property
    def comunicable(self) -> bool:
        # Hay algo para decirle al usuario, aunque sea parcial o sin verificar.
        return any(
            c is not None and c.valor is not None
            for c in (self.marca, self.droga, self.dosis)
        )


def _extraer_entidades(tokens: list[str], etiquetas: list[str], marginales) -> dict:
    # Agrupa tokens BIO contiguos en entidades con su confianza CRF.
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
    # Post-filtro + clasificador de léxico sobre las palabras de una entidad.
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



def _elegir_candidata(
    candidatas: list[tuple[list[str], float]], campo: str, umbral: float
) -> tuple[str | None, float, str]:
    # Elige, entre todas las entidades que el CRF propuso para un campo, la que
    # mejor valida contra el léxico. Devuelve (valor, confianza, texto_ocr).
    #
    # El CRF suele proponer más de una candidata: la marca real y algún fragmento
    # de leyenda del envase. Quedarse con la de mayor confianza del CRF descartaba
    # la correcta antes de mirarla (falla real: en una caja de ALPLAX el CRF
    # prefirió "PSI IV" con 0.96 sobre "ALPLAX 0,5" con 0.77, y ALPLAX -que el
    # clasificador valida a 0.97- nunca llegaba a evaluarse). Se evalúan todas y
    # gana la de mayor confianza final, que sigue siendo el mínimo entre CRF y
    # clasificador: el criterio conservador no cambia, solo el orden en que se
    # miran las candidatas.
    excluir = SALES_QUIMICAS if campo == "DROGA" else LABORATORIOS | PALABRAS_NO_MARCA
    mejor: tuple[str, float, str] | None = None
    respaldo: tuple[float, float, str] | None = None
    for palabras, conf_crf in candidatas:
        valor, conf_clf = _reconocer_entidad(palabras, umbral, excluir)
        confianza = min(conf_crf, conf_clf)
        texto_original = " ".join(palabras)
        # Si ninguna valida, se informa la que el CRF prefirió, para conservar la
        # trazabilidad de lo que el OCR leyó.
        if respaldo is None or conf_crf > respaldo[0]:
            respaldo = (conf_crf, confianza, texto_original)
        # Una marca compuesta solo por formas farmacéuticas no identifica nada.
        solo_forma = valor is not None and campo == "MARCA" and all(
            _norm(p) in FORMAS_FARMACEUTICAS for p in valor.split()
        )
        if valor is not None and confianza >= umbral and not solo_forma:
            if mejor is None or confianza > mejor[1]:
                mejor = (valor, confianza, texto_original)
    if mejor is not None:
        return mejor
    _, confianza, texto_original = respaldo
    return None, confianza, texto_original


def identificar(texto_ocr: str, umbral: float = UMBRAL_DEFAULT) -> Identificacion:
    # Identifica marca, droga y dosis a partir del texto crudo del OCR.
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

    # MARCA y DROGA: todas las entidades del CRF -> post-filtro + clasificador.
    # Confianza final conservadora: mínimo entre la del CRF y la del clasificador.
    for campo, nombre in (("MARCA", "marca"), ("DROGA", "droga")):
        if not entidades[campo]:
            resultado.alertas.append(f"No se encontró {nombre} en el texto")
            continue
        valor, confianza, texto_original = _elegir_candidata(
            entidades[campo], campo, umbral
        )
        setattr(resultado, nombre, Campo(valor, confianza, texto_original))
        if valor is None:
            resultado.alertas.append(
                f"No se pudo leer la {nombre} con claridad, volvé a intentar"
            )

    # DOSIS: nunca pasa por un modelo generativo ni clasificador.
    if not entidades["DOSIS"]:
        resultado.alertas.append("No se encontró la dosis en el texto")
    else:
        palabras, conf_crf = max(entidades["DOSIS"], key=lambda e: e[1])
        texto_original = " ".join(palabras)
        dosis, formato_ok = normalizar_dosis(texto_original)
        if formato_ok and conf_crf >= umbral:
            estado, mensaje = _validar_dosis_semantica(resultado, dosis)
        else:
            estado = "rechazada"
            mensaje = "No se pudo leer la dosis con claridad, volvé a intentar"
        if estado == "rechazada":
            resultado.dosis = Campo(None, conf_crf, texto_original)
            resultado.alertas.append(mensaje)
        else:
            resultado.dosis = Campo(
                dosis, conf_crf, texto_original, verificado=(estado == "verificada")
            )
            if estado == "sin_verificar":
                resultado.advertencias.append(mensaje)

    return resultado


def _validar_dosis_semantica(resultado: Identificacion, dosis: str) -> tuple[str, str]:
    # Reglas de seguridad semántica sobre una dosis bien formada. Devuelve
    # (estado, mensaje) con estado en {"verificada", "sin_verificar", "rechazada"}.
    #
    # Las dos reglas tienen fuerza distinta, y la evidencia de las 94 fotos es lo
    # que las separa (notebook 08):
    #
    # 1. COHERENCIA (veto). Una dosis sin marca ni droga aceptadas es inútil para
    #    el usuario y peligrosa: fue el caso del "3%" leído del diseño de una caja,
    #    que pasaba el CRF con 0.99 y tenía formato válido. Se sigue rechazando.
    #
    # 2. REGISTRO (señal). Que la dosis figure entre las registradas para ese
    #    medicamento se usa ahora como grado de certeza y no como veto. Motivo: de
    #    las 58 dosis con verdad conocida, 16 se rechazaban por esta regla y las 16
    #    eran lecturas CORRECTAS — presentaciones reales ausentes del maestro
    #    (Tafirol Forte 650 mg, Relpax 40 mg, Raquiferol 25.000 UI). El registro
    #    disponible (Vademécum 2018 + PAMI) tiene huecos, y no poder confirmar un
    #    dato no equivale a que el dato sea falso. Se informa advirtiendo la
    #    limitación, que es lo que haría un profesional ante un envase que no
    #    puede contrastar.
    m = _modelos()
    marca_ok = resultado.marca is not None and resultado.marca.valor is not None
    droga_ok = resultado.droga is not None and resultado.droga.valor is not None
    if not marca_ok and not droga_ok:
        return "rechazada", (
            "Se leyó una dosis pero no la marca ni la droga; volvé a intentar"
        )

    conocidas: set[str] = set()
    if marca_ok:
        for palabra in resultado.marca.valor.split():
            conocidas |= m["dosis_por_marca"].get(_norm(palabra), set())
    if droga_ok:
        conocidas |= m["dosis_por_droga"].get(_norm(resultado.droga.valor), set())

    if _norm_dosis(dosis) in conocidas:
        return "verificada", ""
    return "sin_verificar", (
        "La dosis leída no figura en el registro oficial para este medicamento: "
        "se informa sin poder confirmarla"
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
            sello = "" if campo.verificado else "  [SIN VERIFICAR]"
            print(f"  {nombre.upper():<6} {campo.valor}{sello}  (conf {campo.confianza:.2f}, OCR: '{campo.texto_ocr}')")
    for advertencia in r.advertencias:
        print(f"  ADVERTENCIA: {advertencia}")
    for alerta in r.alertas:
        print(f"  ALERTA: {alerta}")
    if r.confiable:
        print("  Lectura completa y confiable")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        _demo(" ".join(sys.argv[1:]))
    else:
        _demo("TAFIROL Paracetam0l 500 mg comp.x 20 Lote A4521 Vto 08/2027 Industria Argentina Genomma Lab")
