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

# Plausibilidad farmacéutica de la dosis
#
# La validación de formato verifica sintaxis, no plausibilidad: "3%" es una dosis
# sintácticamente perfecta, y por eso un "3%" leído de un elemento gráfico del
# diseño de una caja de IBUPIRAC atravesó todas las defensas (sección 7). Mientras
# la validación contra el registro operó como veto, ese caso quedaba cubierto;
# al pasar a señal de certeza (para no perder presentaciones ausentes del maestro)
# hace falta recuperar la defensa por otra vía que no dependa de que la dosis
# exacta esté registrada.

UNIDADES_EQUIV = {"µg": "mcg", "ug": "mcg", "u.i.": "ui", "u.i": "ui"}

# Familia de magnitud de cada unidad. La comparación contra el registro se hace
# por familia y no por símbolo: mg y mcg miden lo mismo en escalas distintas, y
# exigir el símbolo exacto rechazaba lecturas correctas (falla real: SL B12 "1 mg"
# descartada porque la vitamina B12 figura en el maestro en microgramos).
FAMILIA_UNIDAD = {
    "mg": "masa", "mcg": "masa", "g": "masa",
    "%": "porcentaje",
    "ui": "actividad",
    "ml": "volumen",
}

# Rangos plausibles por unidad, generosos a propósito: solo descartan lo absurdo.
# Los extremos salen de medicamentos reales (etinilestradiol 0,03 mg;
# vitamina B12 5.000 mcg; vitamina D 100.000 UI; peróxido de benzoilo 10%).
RANGOS_PLAUSIBLES = {
    "mg": (0.01, 5000.0),
    "mcg": (0.5, 50_000.0),
    "g": (0.01, 500.0),
    "ui": (1.0, 10_000_000.0),
    "%": (0.001, 100.0),
    "ml": (0.1, 1000.0),
}

# Formas farmacéuticas leídas del propio envase (no del maestro). Un sólido oral
# nunca se dosifica en porcentaje: el porcentaje es de suspensiones, cremas y
# gotas. Es lo único que separa "IBUPIRAC comprimidos 600 mg" de "IBUPIRAC
# suspensión 4%", ambos productos reales de la misma marca — por eso el índice de
# unidades por medicamento no alcanza para descartar el "3%".
SOLIDOS_ORALES = {
    "comprimido", "comprimidos", "comp", "capsula", "capsulas", "caps",
    "gragea", "grageas", "tableta", "tabletas", "recubierto", "recubiertos",
    "recubiertas", "blanda", "blandas", "masticable", "masticables",
}
NO_SOLIDOS = {
    "suspension", "jarabe", "solucion", "gotas", "crema", "gel", "unguento",
    "pomada", "locion", "aerosol", "spray", "emulsion", "ampolla", "ampollas",
    "inyectable", "colirio", "oftalmica", "topico", "topica", "shampoo",
    "ovulo", "ovulos", "supositorio", "supositorios", "polvo", "nebulizacion",
    "oral",  # "suspensión oral" sin la palabra suspensión legible
}

UNIDAD_RE = re.compile(r"^([\d./]+)\s*([a-zµ%][a-zµ%./\s\d]*)$")
# "25.000 UI": punto de miles, no decimal. El primer dígito no puede ser cero:
# "0.125" (pramipexol 0,125 mg) es un decimal, y antes se leía como 125.
MILES_RE = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")
# "2 g/100 ml" es una concentración; "20 g" a secas, en una crema, es el contenido
# del pomo. El denominador es lo que los distingue.
DENOMINADOR_RE = re.compile(r"/\s*\d*\s*m?l")


def _numero(texto: str) -> float | None:
    # "25.000" son veinticinco mil, "0.03" son tres centésimas.
    if MILES_RE.match(texto):
        texto = texto.replace(".", "")
    try:
        return float(texto)
    except ValueError:
        return None


def _unidad_y_valores(dosis: str) -> tuple[str | None, list[float]]:
    # Descompone una dosis normalizada en (unidad base, valores numéricos).
    # "50/500 mg" -> ("mg", [50, 500]) · "2 g/100 ml" -> ("g", [2])
    m = UNIDAD_RE.match(_norm(dosis))
    if not m:
        return None, []
    numeros, unidad = m.groups()
    unidad = unidad.strip().split("/")[0].strip().rstrip(".")
    unidad = UNIDADES_EQUIV.get(unidad, unidad)
    valores = [v for v in (_numero(n) for n in numeros.split("/") if n) if v is not None]
    return unidad, valores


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
        # Índice de UNIDADES (mg, %, UI...) por medicamento. Es mucho más laxo que
        # el de dosis exactas: el maestro puede no tener la presentación de 650 mg
        # de un paracetamol, pero que el paracetamol se dosifica en miligramos —y
        # nunca en porcentaje— está registrado de sobra. Eso permite descartar
        # unidades imposibles sin exigir que la dosis exacta figure.
        unidades_por_marca: dict[str, set] = defaultdict(set)
        unidades_por_droga: dict[str, set] = defaultdict(set)
        # Qué principios activos corresponden a cada palabra de marca. Se usa al
        # combinar varias capturas, para detectar que la marca y la droga vengan
        # de envases distintos (ver fusionar). Se construye con TODAS las filas,
        # también las que no registran dosis.
        drogas_por_marca: dict[str, set] = defaultdict(set)
        # Dosis registradas por NÚCLEO de la marca (su primera palabra), separadas
        # en combinadas ("160/4.5 mcg") y simples ("5 mg"). Se usan para no
        # atribuir a una sola droga una cifra que es parte de un combinado (ver
        # _ajustar_dosis_combinada). Por núcleo y no por palabra: "NABILA" (5 mg)
        # y "NABILA D" (5/12.5 mg) comparten núcleo, pero "FACTOR AG" no debe
        # cruzarse con cualquier otro producto que tenga la palabra "FACTOR".
        combinadas_por_nucleo: dict[str, set] = defaultdict(set)
        simples_por_nucleo: dict[str, set] = defaultdict(set)
        # Nombres comerciales completos cuyo núcleo tiene 1 o 2 caracteres ("T4
        # MONTPELLIER 125", "SL B12"). Ver _marca_por_nombre_corto.
        nombres_cortos: set[tuple[str, ...]] = set()
        with open(MASTER, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                palabras_nombre = [
                    _norm(p.strip("()[]{},.;:")) for p in row["nombre_comercial"].split()
                ]
                if len(palabras_nombre) >= 2 and len(palabras_nombre[0]) <= 2:
                    nombres_cortos.add(tuple(palabras_nombre))
                drogas_fila = {
                    _norm(m) for m in re.split(r"\s*\+\s*", row["principio_activo"])
                    if m.strip()
                }
                palabras_marca = [
                    p.strip("()[]{},.;:") for p in row["nombre_comercial"].split()
                ]
                palabras_marca = [
                    p for p in palabras_marca if len(p) >= 3 and not p.isdigit()
                ]
                for palabra in palabras_marca:
                    drogas_por_marca[_norm(palabra)] |= drogas_fila
                if not row["dosis"]:
                    continue
                variantes = _variantes_dosis(row["dosis"])
                unidad, _ = _unidad_y_valores(row["dosis"])
                nombre = row["nombre_comercial"].split()
                if nombre:
                    nucleo = _norm(nombre[0].strip("()[]{},.;:"))
                    if DOSIS_COMPUESTA_RE.match(_norm_dosis(row["dosis"])):
                        combinadas_por_nucleo[nucleo].add(row["dosis"])
                    else:
                        simples_por_nucleo[nucleo].add(_norm_dosis(row["dosis"]))
                for palabra in palabras_marca:
                    dosis_por_marca[_norm(palabra)] |= variantes
                    if unidad:
                        unidades_por_marca[_norm(palabra)].add(unidad)
                for mencion in drogas_fila:
                    dosis_por_droga[mencion] |= variantes
                    if unidad:
                        unidades_por_droga[mencion].add(unidad)
        _cache["dosis_por_marca"] = dict(dosis_por_marca)
        _cache["dosis_por_droga"] = dict(dosis_por_droga)
        _cache["unidades_por_marca"] = dict(unidades_por_marca)
        _cache["unidades_por_droga"] = dict(unidades_por_droga)
        _cache["drogas_por_marca"] = dict(drogas_por_marca)
        _cache["combinadas_por_nucleo"] = dict(combinadas_por_nucleo)
        _cache["simples_por_nucleo"] = dict(simples_por_nucleo)
        _cache["nombres_cortos"] = nombres_cortos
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

    def __post_init__(self):
        # Un campo rechazado (sin valor) no está verificado contra nada. Antes
        # quedaba con el True por defecto, se guardaba así en la base y la
        # métrica de verificación de /metricas contaba esos rechazos como
        # verificados, inflando la cifra.
        if self.valor is None:
            self.verificado = False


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
    # El motor óptico leyó texto con buena confianza, aunque no se haya podido
    # identificar nada. Lo informa quien tiene la confianza del OCR (la API, ver
    # marcar_lectura_clara); el pipeline solo recibe el texto.
    lectura_clara: bool = False

    @property
    def confiable(self) -> bool:
        # Certeza plena: todo lo leído se verificó contra el registro oficial.
        return not self.alertas and not self.advertencias

    @property
    def nivel(self) -> str:
        # Cuánto se pudo leer, con independencia de la certeza: son dos ejes
        # distintos (se puede tener los tres campos con la dosis sin verificar).
        leidos = sum(
            c is not None and c.valor is not None
            for c in (self.marca, self.droga, self.dosis)
        )
        if leidos == 3:
            return "completo"
        return "parcial" if leidos else "insuficiente"

    @property
    def estado(self) -> str:
        # Los dos ejes (cuánto se leyó y con cuánta certeza) resumidos en una
        # sola clave, para que la app elija cómo presentar el resultado sin
        # tener que recombinarlos ni interpretar el texto de `titulo_estado`.
        nivel = self.nivel
        if nivel == "insuficiente":
            return "ilegible"
        if nivel == "parcial":
            return "incompleto"
        return "reconocido" if self.confiable else "sin_confirmar"

    @property
    def titulo_estado(self) -> str:
        # Rótulo corto del resultado, para encabezar la pantalla. Vive acá por
        # la misma razón que `mensaje`: la redacción de lo que se puede afirmar
        # y lo que no es la parte con riesgo sanitario, y conviene en un solo
        # lugar en vez de repetida en cada cliente.
        if self.estado == "ilegible" and self.lectura_clara:
            return "Producto no reconocido"
        return {
            "reconocido": "Medicamento reconocido",
            "sin_confirmar": "Reconocido, sin confirmar",
            "incompleto": "Lectura incompleta",
            "ilegible": "No pude leer el envase",
        }[self.estado]

    @property
    def mensaje(self) -> str:
        # Texto sugerido para verbalizar, compuesto con reglas fijas.
        return _componer_mensaje(self)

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


# Símbolos que el envase imprime pegados a la palabra y el OCR arrastra: el ®
# junto al nombre comercial, comillas, viñetas. El clasificador de léxico ya los
# descartaba, pero el CRF los veía y su confianza se desplomaba: en una caja de
# ENANTYUM el motor devolvió "Enantyum?" (así lee el ®) y la marginal del CRF
# cayó de 1.00 a 0.44, por debajo del umbral, tirando abajo la marca aunque el
# clasificador la reconociera con 0.86. La confianza final es el mínimo de ambas.
BORDES_RUIDO = "\"'“”®™*.,;:/|()[]{}¡!¿?_"


def _limpiar_borde(token: str) -> str:
    # Quita los símbolos del borde. Si el token es solo puntuación (basura de
    # logos que el CRF aprende a etiquetar como ruido), se devuelve intacto.
    limpio = token.strip(BORDES_RUIDO)
    return limpio if limpio and any(c.isalnum() for c in limpio) else token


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



def _marca_por_nombre_corto(
    candidatas: list[tuple[list[str], float]], umbral: float
) -> Campo | None:
    # Marcas cuyo núcleo tiene 1 o 2 caracteres, como "T4". El post-filtro de
    # _reconocer_entidad descarta las palabras de menos de 3 caracteres (para no
    # tomar basura de logos como "SS" o "IV") y el clasificador no tiene clases
    # tan cortas, así que estas marcas no salían nunca: en la caja de T4
    # MONTPELLIER el OCR leía "T4 Montpellier 125" perfecto y la marca se
    # rechazaba en todas las tomas.
    #
    # Aceptar la palabra corta sola sería peligroso: entre los núcleos cortos del
    # registro están "LA", "IM" (intramuscular), "SL" (sublingual), "CO" u "ON",
    # que aparecen sueltos en cualquier envase. Por eso se exige que lo que el
    # CRF marcó como marca reproduzca, palabra por palabra, un nombre comercial
    # COMPLETO del registro. Es una verificación exacta, sí o no, sin similitud.
    # Medido sobre 187 lecturas reales: se activa solo en las cajas de T4, sin
    # ningún falso positivo.
    nombres = _modelos()["nombres_cortos"]
    for palabras, conf_crf in candidatas:
        limpias = [_limpiar_borde(p) for p in palabras]
        if conf_crf < umbral or tuple(_norm(p) for p in limpias) not in nombres:
            continue
        # La cifra que acompaña al nombre ("T4 MONTPELLIER 125") es la dosis, no
        # parte de la marca que se dice.
        valor = " ".join(p for p in limpias if not p.isdigit()).upper()
        return Campo(valor, conf_crf, " ".join(palabras))
    return None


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
    # Las tres listas valen para los dos campos. Antes cada una se aplicaba a un
    # solo campo y la palabra se colaba por el otro (fallas reales): "base" de
    # "salbutamol base" salió como MARCA en VENTOLIN, "para" salió como DROGA en
    # TOFLUX ("para para"), y en el holdout el laboratorio "TRB" salió como droga
    # de ORAVIL. Ninguna de estas palabras es marca ni principio activo por sí sola.
    excluir = SALES_QUIMICAS | LABORATORIOS | PALABRAS_NO_MARCA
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

    # El CRF recibe los tokens sin la puntuación de los bordes; las entidades se
    # arman con los tokens ORIGINALES, para que la trazabilidad siga mostrando lo
    # que el OCR entregó realmente.
    marcas_gaz, drogas_gaz = m["gazetteers"]
    features = sequence_features(
        [_limpiar_borde(t) for t in tokens], marcas_gaz, drogas_gaz
    )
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
        if valor is None and campo == "MARCA":
            corta = _marca_por_nombre_corto(entidades[campo], umbral)
            if corta is not None:
                resultado.marca = corta
                continue
        setattr(resultado, nombre, Campo(valor, confianza, texto_original))
        if valor is None:
            resultado.alertas.append(
                f"No se pudo leer la {nombre} con claridad, volvé a intentar"
            )

    # DOSIS: nunca pasa por un modelo generativo ni clasificador.
    if not entidades["DOSIS"]:
        inferida = _dosis_junto_a_la_marca(resultado, tokens)
        if inferida is not None:
            resultado.dosis = Campo(inferida, resultado.marca.confianza, inferida)
        else:
            resultado.alertas.append("No se encontró la dosis en el texto")
    else:
        palabras, conf_crf = max(entidades["DOSIS"], key=lambda e: e[1])
        texto_original = " ".join(palabras)  # trazabilidad: lo que entregó el OCR
        # La normalización trabaja sobre el texto sin puntuación de borde: el OCR
        # arrastra el signo que sigue a la cifra en el envase ("50 mcg;", "5 mg.",
        # "875 mg,") y esas tres dosis, correctas, se descartaban por el símbolo.
        dosis, formato_ok = normalizar_dosis(
            " ".join(_limpiar_borde(p) for p in palabras)
        )
        if formato_ok and conf_crf >= umbral:
            estado, mensaje = _validar_dosis_semantica(resultado, dosis, texto_ocr)
            dosis, estado, mensaje = _ajustar_dosis_combinada(
                resultado, dosis, estado, mensaje
            )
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


# Fusión de varias capturas
#
# El análisis de umbrales situó el techo de identificación completa en 24 %: el
# problema no es que los campos no se lean, sino que rara vez se leen los tres en
# una misma fotografía (la marca suele ser legible de frente y la fórmula, en un
# lateral). Combinar dos o tres tomas quedándose con la mejor lectura de cada
# campo ataca eso sin relajar ninguna validación.

def _una_sola_marca(lecturas: list[tuple[Identificacion, str]]) -> bool:
    # ¿Las tomas aceptadas nombran una única marca? Se comparan por palabras, no
    # por cadena: "MUPAX" y "MUPAX CREMA", o "TAFIROL" y "TAFIROL FORTE", son el
    # mismo envase leído con distinto alcance, mientras que "ENANTYUM" y "TAFIROL"
    # no comparten ninguna palabra y son envases diferentes.
    marcas = [
        {_norm(p) for p in r.marca.valor.split() if len(p) >= 3}
        for r, _ in lecturas
        if r.marca is not None and r.marca.valor is not None
    ]
    return all(a & b for a in marcas for b in marcas)


def _marca_y_droga_coherentes(marca: str | None, droga: str | None) -> bool:
    # ¿La marca y el principio activo corresponden al mismo medicamento?
    #
    # La comparación es por palabras y no por cadena completa: el envase imprime
    # "dexketoprofeno trometamina" donde el registro dice "dexketoprofeno", y
    # exigir igualdad exacta marcaba como incompatible una lectura correcta.
    #
    # Solo concluye cuando hay evidencia: si la marca no figura en el registro no
    # se puede afirmar nada y se deja pasar, igual que en el resto del pipeline.
    if not marca or not droga:
        return True
    m = _modelos()
    registradas: set[str] = set()
    for palabra in marca.split():
        registradas |= m["drogas_por_marca"].get(_norm(palabra), set())
    if not registradas:
        return True
    palabras_leidas = {p for p in _norm(droga).split() if len(p) >= 4}
    palabras_registradas = {
        p for d in registradas for p in d.split() if len(p) >= 4
    }
    return bool(palabras_leidas & palabras_registradas)


def fusionar(
    lecturas: list[tuple[Identificacion, str]],
    umbral: float = UMBRAL_DEFAULT,
) -> Identificacion:
    # Combina varias capturas del mismo envase en una sola identificación.
    # Cada elemento es (identificación, texto OCR de esa foto).
    if not lecturas:
        return Identificacion(alertas=["No se recibió ninguna imagen"])
    if len(lecturas) == 1:
        return lecturas[0][0]

    fusionada = Identificacion()

    # Marca y droga: la lectura aceptada de mayor confianza. Si ninguna capturó
    # el campo, se conserva la mejor rechazada para no perder la trazabilidad.
    for nombre in ("marca", "droga"):
        aceptadas = [
            getattr(r, nombre) for r, _ in lecturas
            if getattr(r, nombre) is not None and getattr(r, nombre).valor is not None
        ]
        if aceptadas:
            setattr(fusionada, nombre, max(aceptadas, key=lambda c: c.confianza))
            continue
        rechazadas = [getattr(r, nombre) for r, _ in lecturas if getattr(r, nombre) is not None]
        if rechazadas:
            setattr(fusionada, nombre, max(rechazadas, key=lambda c: c.confianza))
            fusionada.alertas.append(
                f"No se pudo leer la {nombre} con claridad, volvé a intentar"
            )
        else:
            fusionada.alertas.append(f"No se encontró {nombre} en el texto")

    # La marca y la droga pueden venir de fotos distintas, y ese es un riesgo que
    # solo existe al fusionar: si el usuario fotografía dos envases diferentes, se
    # arma un medicamento inexistente en el que cada dato, por separado, parece
    # correcto. Falla detectada al probar: "TAFIROL" (paracetamol) combinado con
    # "dexketoprofeno" de otra caja pasaba sin ninguna alerta. Ante incoherencia
    # se descarta la combinación y se informa la captura más completa.
    marca_val = fusionada.marca.valor if fusionada.marca else None
    droga_val = fusionada.droga.valor if fusionada.droga else None
    if not _una_sola_marca(lecturas) or not _marca_y_droga_coherentes(marca_val, droga_val):
        mejor, _ = max(
            lecturas,
            key=lambda par: (
                sum(
                    c is not None and c.valor is not None
                    for c in (par[0].marca, par[0].droga, par[0].dosis)
                ),
                max(
                    (c.confianza for c in (par[0].marca, par[0].droga, par[0].dosis)
                     if c is not None),
                    default=0.0,
                ),
            ),
        )
        mejor.alertas.append(
            "Las fotos parecen de envases distintos: se informa solo una de ellas"
        )
        return mejor

    # Dosis: se elige la mejor y se REVALIDA contra la marca y la droga que
    # quedaron. Es imprescindible: la dosis pudo haberse aceptado en su foto
    # contra una marca distinta de la que finalmente ganó, y una dosis correcta
    # para un medicamento es incorrecta para otro. Se revalida con el texto de la
    # foto de la que salió, que es el que describe su forma farmacéutica.
    candidatas = [
        (r.dosis, texto) for r, texto in lecturas
        if r.dosis is not None and r.dosis.valor is not None
    ]
    if candidatas:
        campo, texto = max(candidatas, key=lambda c: c[0].confianza)
        estado, mensaje = _validar_dosis_semantica(fusionada, campo.valor, texto)
        valor, estado, mensaje = _ajustar_dosis_combinada(
            fusionada, campo.valor, estado, mensaje
        )
        if estado == "rechazada":
            fusionada.dosis = Campo(None, campo.confianza, campo.texto_ocr)
            fusionada.alertas.append(mensaje)
        else:
            fusionada.dosis = Campo(
                valor, campo.confianza, campo.texto_ocr,
                verificado=(estado == "verificada"),
            )
            if estado == "sin_verificar":
                fusionada.advertencias.append(mensaje)
    else:
        rechazadas = [r.dosis for r, _ in lecturas if r.dosis is not None]
        if rechazadas:
            fusionada.dosis = max(rechazadas, key=lambda c: c.confianza)
            fusionada.alertas.append(
                "No se pudo leer la dosis con claridad, volvé a intentar"
            )
        else:
            fusionada.alertas.append("No se encontró la dosis en el texto")

    return fusionada


# Composición del mensaje hablado
#
# El backend arma la frase, y no solo los datos, porque en esta aplicación el
# mensaje ES el producto: no hay interfaz visual donde componer. Centralizarlo
# tiene además una razón de seguridad: la salvedad de que una dosis no pudo
# confirmarse viaja pegada al dato, y no como un paso adicional que el cliente
# deba acordarse de reproducir. Los campos estructurados se siguen exponiendo
# igual, de modo que la aplicación puede componer distinto si lo necesita.
#
# La composición es determinística, sin plantillas generativas: el valor de la
# dosis se inserta tal cual quedó validado y NUNCA se reescribe. Lo único que se
# transforma es la unidad, que se expande a su forma hablada porque un lector de
# pantalla pronuncia "mg" como dos letras sueltas.

UNIDADES_HABLADAS = {
    "mg": ("miligramo", "miligramos"), "mcg": ("microgramo", "microgramos"),
    "g": ("gramo", "gramos"), "ml": ("mililitro", "mililitros"),
    "ui": ("unidad internacional", "unidades internacionales"),
    "%": ("por ciento", "por ciento"),
}

UNIDAD_FINAL_RE = re.compile(r"^(.*?)\s*(mg|mcg|µg|ug|g|ml|ui|%)$", re.IGNORECASE)
# "2 g/100 ml": numerador y denominador con unidades propias, se leen "por".
DOSIS_RAZON_RE = re.compile(
    r"^([\d.,/]+)\s*(mg|mcg|µg|ug|g|ml|ui|%)\s*/\s*([\d.,]*)\s*(mg|mcg|µg|ug|g|ml)$",
    re.IGNORECASE,
)


def _hablar_unidad(numero: str, unidad: str) -> str | None:
    formas = UNIDADES_HABLADAS.get(UNIDADES_EQUIV.get(unidad.lower(), unidad.lower()))
    if not formas:
        return None
    singular, plural = formas
    return f"{numero} {singular if numero.strip() == '1' else plural}".strip()


def _dosis_hablada(dosis: str) -> str:
    # "500 mg" -> "500 miligramos" · "2%" -> "2 por ciento" · "1 g" -> "1 gramo"
    # · "2 g/100 ml" -> "2 gramos por 100 mililitros".
    # Ante una forma que no se reconoce se devuelve intacta: es preferible que el
    # lector pronuncie mal la unidad a alterar un número.
    dosis = dosis.strip()
    m = DOSIS_RAZON_RE.match(dosis)
    if m:
        num, uni, den, uni_den = m.groups()
        izq = _hablar_unidad(num, uni)
        # "5 mg/ml" no lleva número en el denominador: se lee "por mililitro".
        der = _hablar_unidad(den, uni_den) if den else _hablar_unidad("1", uni_den)
        if izq and der:
            return f"{izq} por {der if den else der.removeprefix('1 ')}"
        return dosis
    m = UNIDAD_FINAL_RE.match(dosis)
    if not m:
        return dosis
    numero, unidad = m.groups()
    # Dosis combinada "160/4.5 mcg": un lector de pantalla leería la barra. Se
    # dice "160 y 4.5 microgramos" ("100, 40 y 10 miligramos" con tres cifras),
    # sin tocar ninguna de las cifras.
    partes = [p.strip() for p in numero.split("/")]
    if len(partes) > 1 and all(partes):
        numero = ", ".join(partes[:-1]) + " y " + partes[-1]
    return _hablar_unidad(numero, unidad) or dosis


# Lectura clara del motor óptico
#
# Cuando no se identificó nada, "no pude leer el envase" es falso si el texto se
# leyó bien y lo que falta es reconocer el producto: un sensor de glucosa
# (SIBIONICS, OCR 95/100) o un medicamento ausente del registro (RELPAX, 94/100).
# En las 187 lecturas reales, toda la basura del OCR quedó en 56/100 o menos y
# esos casos por encima de 80: el umbral de 70 deja margen, y ante la duda se
# mantiene el mensaje de siempre, que también es seguro.
UMBRAL_LECTURA_CLARA = 70.0
PALABRA_LEGIBLE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}")


def marcar_lectura_clara(ident: Identificacion, texto: str, confianza_ocr: float) -> None:
    # Confianza alta del OCR y al menos una palabra: un texto vacío con
    # confianza alta no es una lectura.
    ident.lectura_clara = (
        confianza_ocr >= UMBRAL_LECTURA_CLARA and bool(PALABRA_LEGIBLE.search(texto))
    )


def _componer_mensaje(r: Identificacion) -> str:
    marca = r.marca.valor if r.marca and r.marca.valor else None
    droga = r.droga.valor if r.droga and r.droga.valor else None
    dosis = r.dosis.valor if r.dosis and r.dosis.valor else None

    if not (marca or droga or dosis):
        if r.lectura_clara:
            # El texto se leyó bien y no corresponde a nada del registro: pedir
            # otra foto sería inútil. No se afirma que no sea un medicamento,
            # porque puede serlo y faltar en el registro (RELPAX, TEZULINA).
            return (
                "Pude leer el envase, pero no reconozco el producto. Puede que no "
                "sea un medicamento o que no esté en el registro que uso."
            )
        return (
            "No pude leer el envase. Probá de nuevo enfocando el frente de la caja."
        )

    # Frase principal: lo que sí se leyó, en orden de utilidad para el usuario.
    partes = [p for p in (marca, droga) if p]
    principal = "Es " + ", ".join(partes) if partes else "Leí"
    if dosis:
        principal += f" {_dosis_hablada(dosis)}"
    frases = [principal.strip() + "."]

    # Salvedades sobre lo que sí se comunica.
    if r.dosis is not None and r.dosis.valor is not None and not r.dosis.verificado:
        frases.append("No pude confirmar la dosis en el registro oficial.")

    # Lo que falta, en una sola frase y con una acción concreta.
    faltan = [
        nombre
        for nombre, campo in (("la marca", r.marca), ("el principio activo", r.droga),
                              ("la dosis", r.dosis))
        if campo is None or campo.valor is None
    ]
    if faltan:
        if len(faltan) == 1:
            enumerado = faltan[0]
        else:
            enumerado = ", ".join(faltan[:-1]) + " ni " + faltan[-1]
        frases.append(f"No pude leer {enumerado}. Probá otra foto más cerca.")
    return " ".join(frases)


NUMERO_SOLO = re.compile(r"^\d+(?:[.,]\d+)?$")
DOSIS_REGISTRADA = re.compile(r"^(\d+(?:\.\d+)?)([a-z%]+)$")


def _dosis_junto_a_la_marca(
    resultado: Identificacion, tokens: list[str]
) -> str | None:
    # Recupera la dosis cuando el envase imprime el número SIN la unidad, pegado
    # al nombre comercial: "Losacor 50" es losartán 50 mg, pero la caja no escribe
    # "mg" en ninguna parte. Son 448 de los 5.946 medicamentos del maestro
    # (Tranquinal 0.5, Cardiorex 10, Tryptanol 25, Broncolium 200...).
    #
    # La unidad NO se inventa: se recupera del registro oficial. Solo se informa
    # si esa cifra figura como dosis de esa marca, con una única unidad posible.
    #
    # Tres restricciones que acotan el riesgo, porque esta es la primera vía por
    # la que una dosis entra sin haber sido leída completa del envase:
    #   1. Solo actúa si el CRF no encontró ninguna dosis en el texto: nunca
    #      reemplaza ni sortea una lectura que fue rechazada por las validaciones.
    #   2. El número tiene que estar pegado a la marca (los dos tokens
    #      siguientes), no en cualquier parte del envase: así el "30" de
    #      "30 comprimidos" o el "2027" de un vencimiento quedan fuera.
    #   3. Si la cifra admite más de una unidad en el registro, se descarta por
    #      ambigüedad.
    m = _modelos()
    if resultado.marca is None or resultado.marca.valor is None:
        return None
    registradas: set[str] = set()
    for palabra in resultado.marca.valor.split():
        registradas |= m["dosis_por_marca"].get(_norm(palabra), set())
    if not registradas:
        return None

    palabras_marca = {_norm(p) for p in resultado.marca.valor.split()}
    limpios = [_limpiar_borde(t) for t in tokens]
    numeros: set[str] = set()
    for i, token in enumerate(limpios):
        if _norm(token) not in palabras_marca:
            continue
        for j in (i + 1, i + 2):
            if j < len(limpios) and NUMERO_SOLO.match(limpios[j]):
                numeros.add(_norm(limpios[j]))

    candidatas = set()
    for numero in numeros:
        for registrada in registradas:
            match = DOSIS_REGISTRADA.match(registrada)
            if match and match.group(1) == numero:
                candidatas.add(f"{match.group(1)} {match.group(2)}")
    return candidatas.pop() if len(candidatas) == 1 else None


def _dosis_plausible(
    resultado: Identificacion, dosis: str, texto_ocr: str,
    marca_ok: bool, droga_ok: bool,
) -> tuple[bool, str]:
    # Plausibilidad farmacéutica: descarta dosis sintácticamente válidas pero
    # imposibles. A diferencia de la validación contra el registro, esto NO exige
    # que la presentación exacta esté en el maestro, así que no castiga a los
    # medicamentos cuya dosis no figura. Es veto y no señal: una dosis imposible
    # no es "no verificable", es incorrecta.
    m = _modelos()
    unidad, valores = _unidad_y_valores(dosis)
    if unidad is None or not valores:
        return True, ""  # no se pudo analizar: no se concluye nada

    # 1. Rango absoluto por unidad. Independiente del maestro.
    rango = RANGOS_PLAUSIBLES.get(unidad)
    if rango and any(not (rango[0] <= v <= rango[1]) for v in valores):
        return False, (
            "La dosis leída está fuera de los valores posibles, volvé a intentar"
        )

    # 2. La unidad debe ser una de las que ese medicamento usa. Un ibuprofeno se
    #    dosifica en miligramos, nunca en porcentaje: así se descarta el "3%"
    #    leído del diseño de la caja sin depender de que "600 mg" esté registrado.
    registradas: set[str] = set()
    if marca_ok:
        for palabra in resultado.marca.valor.split():
            registradas |= m["unidades_por_marca"].get(_norm(palabra), set())
    if droga_ok:
        registradas |= m["unidades_por_droga"].get(_norm(resultado.droga.valor), set())
    familias = {FAMILIA_UNIDAD.get(u, u) for u in registradas}
    if familias and FAMILIA_UNIDAD.get(unidad, unidad) not in familias:
        return False, (
            "La dosis leída no está en la unidad que corresponde a este "
            "medicamento, volvé a intentar"
        )

    # 3. Coherencia con la forma farmacéutica impresa en el envase. La forma solo
    #    se da por establecida si el texto menciona un grupo y no el otro: ante
    #    ambigüedad o falta de datos no se concluye nada (el OCR permite inferirla
    #    en 74 de las 94 fotos).
    palabras = {_norm(p).strip(".,;:()") for p in texto_ocr.split()}
    es_solido = bool(palabras & SOLIDOS_ORALES) and not palabras & NO_SOLIDOS
    es_no_solido = bool(palabras & NO_SOLIDOS) and not palabras & SOLIDOS_ORALES

    # 3a. Un comprimido o una cápsula nunca se dosifican en porcentaje.
    if unidad == "%" and es_solido:
        return False, (
            "La dosis leída es un porcentaje pero el envase es de "
            "comprimidos o cápsulas, volvé a intentar"
        )

    # 3b. Una crema o un líquido no expresan su dosis en gramos o mililitros
    #     absolutos: ahí esa cifra es el CONTENIDO del envase ("Crema Rectal 20 g",
    #     "Uso externo 15 g"), no la concentración del principio activo, que se
    #     imprime en % o con denominador (mg/g, g/100 ml). Comunicar el peso del
    #     pomo como si fuera la dosis es engañoso. Fallas reales: Antihemorroidal
    #     "20 g" y Paldar H "15 g".
    if unidad in ("g", "ml") and es_no_solido and not DENOMINADOR_RE.search(_norm(dosis)):
        return False, (
            "La cifra leída parece el contenido del envase y no la dosis, "
            "volvé a intentar"
        )
    return True, ""


def _ajustar_dosis_combinada(
    resultado: Identificacion, dosis: str, estado: str, mensaje: str
) -> tuple[str, str, str]:
    # Dosis de medicamentos combinados: una cifra suelta no se atribuye a una
    # sola droga cuando es parte de una dosis combinada.
    #
    # Falla real (uso de la app, oct 2026): en una caja de FREVIA (budesonida
    # 160 mcg + formoterol 4,5 mcg) el sistema dijo "fumarato formoterol 160
    # microgramos": el 160 es de la budesonida. Cada campo pasaba su validación
    # por separado —el 160 figura en el registro como parte de "160/4.5 mcg"—,
    # pero nada controlaba que la cifra correspondiera a la droga nombrada. El
    # mismo error estaba oculto en FABOGESIC PLEN de las 94 fotos ("pridinol
    # 50 mg", cuando el pridinol es de 4 mg), contado como acierto porque en los
    # compuestos se aceptaba cualquier dosis impresa.
    #
    # Si la marca identificada es un combinado y la cifra leída es SOLO una parte
    # de su dosis registrada, se comunica la dosis combinada completa: es lo que
    # imprime el envase, recuperado del registro y no inventado (mismo principio
    # que _dosis_junto_a_la_marca). No se decide a qué droga pertenece cada cifra
    # por el orden, porque el registro no es confiable en eso (MENSALGIN FORTE
    # figura como "ibuprofeno+codeína" con "30/200 mg", al revés de lo real).
    #
    # No se toca nada si la cifra también es una dosis simple registrada de esa
    # marca (NABILA 5 mg frente a NABILA D 5/12.5 mg), ni si ya se leyó la dosis
    # combinada. Si la cifra aparece en más de una dosis combinada de la marca
    # (FREVIA 160/4.5 y 80/4.5 comparten el 4.5), se rechaza por ambigua.
    if estado == "rechazada" or resultado.marca is None or resultado.marca.valor is None:
        return dosis, estado, mensaje
    leida = _norm_dosis(dosis)
    if DOSIS_COMPUESTA_RE.match(leida):
        return dosis, estado, mensaje
    m = _modelos()
    nucleo = _norm(resultado.marca.valor.split()[0])
    if leida in m["simples_por_nucleo"].get(nucleo, ()):
        return dosis, estado, mensaje
    contienen = {
        combinada for combinada in m["combinadas_por_nucleo"].get(nucleo, ())
        if leida in _variantes_dosis(combinada) - {_norm_dosis(combinada)}
    }
    if not contienen:
        return dosis, estado, mensaje
    if len(contienen) > 1:
        return dosis, "rechazada", (
            "Es un medicamento combinado y la cifra leída corresponde a más de "
            "una presentación; volvé a intentar"
        )
    return contienen.pop(), "verificada", ""


def _validar_dosis_semantica(
    resultado: Identificacion, dosis: str, texto_ocr: str
) -> tuple[str, str]:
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

    plausible, motivo = _dosis_plausible(
        resultado, dosis, texto_ocr, marca_ok, droga_ok
    )
    if not plausible:
        return "rechazada", motivo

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
