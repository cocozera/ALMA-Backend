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

UMBRAL_DEFAULT = 0.70
# La dosis tiene sus propias reglas de seguridad y su confianza es de otra naturaleza.
UMBRAL_DOSIS = 0.50
# Con marca y droga que se confirman entre sí en el registro, alcanza esta confianza.
PISO_COHERENCIA = 0.20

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


UNIDADES_EQUIV = {"µg": "mcg", "ug": "mcg", "u.i.": "ui", "u.i": "ui"}

FAMILIA_UNIDAD = {
    "mg": "masa", "mcg": "masa", "g": "masa",
    "%": "porcentaje",
    "ui": "actividad",
    "ml": "volumen",
}

RANGOS_PLAUSIBLES = {
    "mg": (0.01, 5000.0),
    "mcg": (0.5, 50_000.0),
    "g": (0.01, 500.0),
    "ui": (1.0, 10_000_000.0),
    "%": (0.001, 100.0),
    "ml": (0.1, 1000.0),
}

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
MILES_RE = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")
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

        dosis_por_marca: dict[str, set] = defaultdict(set)
        dosis_por_droga: dict[str, set] = defaultdict(set)
        unidades_por_marca: dict[str, set] = defaultdict(set)
        unidades_por_droga: dict[str, set] = defaultdict(set)
        drogas_por_marca: dict[str, set] = defaultdict(set)
        combinadas_por_nucleo: dict[str, set] = defaultdict(set)
        simples_por_nucleo: dict[str, set] = defaultdict(set)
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
    verificado: bool = True

    def __post_init__(self):
        if self.valor is None:
            self.verificado = False


@dataclass
class Identificacion:
    marca: Campo | None = None
    droga: Campo | None = None
    dosis: Campo | None = None
    # Falta información: la app debe pedir una nueva captura de ese campo.
    alertas: list[str] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)
    lectura_clara: bool = False

    @property
    def confiable(self) -> bool:
        # Certeza plena: todo lo leído se verificó contra el registro oficial.
        return not self.alertas and not self.advertencias

    @property
    def nivel(self) -> str:
        leidos = sum(
            c is not None and c.valor is not None
            for c in (self.marca, self.droga, self.dosis)
        )
        if leidos == 3:
            return "completo"
        return "parcial" if leidos else "insuficiente"

    @property
    def estado(self) -> str:
        nivel = self.nivel
        if nivel == "insuficiente":
            return "ilegible"
        if nivel == "parcial":
            return "incompleto"
        return "reconocido" if self.confiable else "sin_confirmar"

    @property
    def descartados(self) -> bool:
        # Sin datos confirmados, pero con dos candidatos o una dosis: parece un medicamento.
        candidatos = [c for c in (self.marca, self.droga, self.dosis) if c is not None]
        return len(candidatos) >= 2 or self.dosis is not None

    @property
    def titulo_estado(self) -> str:
        if self.estado == "ilegible" and self.descartados:
            return "No pude confirmar el medicamento"
        if self.estado == "ilegible" and self.lectura_clara:
            return "Producto no reconocido"
        return {
            "reconocido": "Medicamento reconocido",
            "sin_confirmar": "Reconocido, sin confirmar",
            "incompleto": "Lectura incompleta",
            "ilegible": "No pude leer el envase",
        }[self.estado]

    @property
    def faltantes(self) -> dict[str, str]:
        # Por qué falta cada dato: no esta en la foto, no figura en el registro o se leyo dudoso.
        motivos = {}
        for nombre in ("marca", "droga", "dosis"):
            campo = getattr(self, nombre)
            if campo is None:
                motivos[nombre] = "no_esta"
            elif campo.valor is None:
                # Con buena lectura, un nombre rechazado es uno que el registro no tiene.
                registrable = nombre != "dosis" and self.lectura_clara
                motivos[nombre] = "no_registrado" if registrable else "dudoso"
        return motivos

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


FORMAS_FARMACEUTICAS = {
    "crema", "polvo", "gel", "jarabe", "comprimido", "comprimidos", "capsula",
    "capsulas", "solucion", "suspension", "gotas", "unguento", "pomada",
    "locion", "aerosol", "spray", "shampoo", "ovulos", "supositorios",
    "inyectable", "oral", "nasal", "forte", "plus", "duo", "pediatrico",
    "blanda", "blandas", "vitamina",  # falla real: "BLANDA"/"VITAMINA" como marca
}

LABORATORIOS = {
    "raffo", "lazar", "montpellier", "gador", "roemmers", "elea", "bago",
    "casasco", "bernabo", "pfizer", "gsk", "sanofi", "bayer", "richmond",
    "sidus", "denver", "finadiet", "klonal", "microsules", "biosintex", "poen",
    "cassara", "dominguez", "siegfried", "genomma", "pasteur", "baliarda",
    "craveri", "aspen", "temis", "phoenix", "tuteur", "andromaco", "raymos",
    "sandoz", "teva", "adium", "northia", "investi", "fabra", "duncan", "trb",
    "laboratorios", "bernabo", "soubeiran", "chobet", "cassara",
}

PALABRAS_NO_MARCA = {
    "para", "con", "sin", "gota", "uso", "via", "cada", "del", "los", "las",
    "por", "una", "cont", "neto", "contenido",
}

SALES_QUIMICAS = {
    "sodico", "sodica", "potasico", "potasica", "calcico", "calcica",
    "clorhidrato", "bromhidrato", "mesilato", "maleato", "sulfato", "fosfato",
    "acetato", "citrato", "tartrato", "succinato", "besilato", "valerato",
    "propionato", "dipropionato", "furoato", "monohidrato", "dihidrato",
    "dihidratado", "anhidro", "anhidra", "micronizado", "micronizada", "base",
}


BORDES_RUIDO = "\"'“”®™*.,;:/|()[]{}¡!¿?_"


def _limpiar_borde(token: str) -> str:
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
    nombres = _modelos()["nombres_cortos"]
    for palabras, conf_crf in candidatas:
        limpias = [_limpiar_borde(p) for p in palabras]
        if conf_crf < umbral or tuple(_norm(p) for p in limpias) not in nombres:
            continue
        valor = " ".join(p for p in limpias if not p.isdigit()).upper()
        return Campo(valor, conf_crf, " ".join(palabras))
    return None


def _elegir_candidata(
    candidatas: list[tuple[list[str], float]], campo: str, umbral: float
) -> tuple[str | None, float, str]:
    excluir = SALES_QUIMICAS | LABORATORIOS | PALABRAS_NO_MARCA
    mejor: tuple[str, float, str] | None = None
    respaldo: tuple[float, float, str] | None = None
    for palabras, conf_crf in candidatas:
        valor, conf_clf = _reconocer_entidad(palabras, umbral, excluir)
        confianza = min(conf_crf, conf_clf)
        texto_original = " ".join(palabras)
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
    # Identifica marca, droga y dosis; si falta alguna, prueba el refuerzo por coherencia.
    resultado = _identificar(texto_ocr, umbral)
    leidas = all(c is not None and c.valor is not None
                 for c in (resultado.marca, resultado.droga))
    if leidas or PISO_COHERENCIA >= umbral:
        return resultado
    reforzado = _identificar(texto_ocr, PISO_COHERENCIA)
    marca, droga = reforzado.marca, reforzado.droga
    if (marca is not None and marca.valor is not None and droga is not None
            and droga.valor is not None and _coherencia_estricta(marca.valor, droga.valor)):
        return reforzado
    return resultado


def _coherencia_estricta(marca: str, droga: str) -> bool:
    # La marca figura en el registro y la droga leída es una de las suyas.
    m = _modelos()
    registradas: set[str] = set()
    for palabra in marca.split():
        registradas |= m["drogas_por_marca"].get(_norm(palabra), set())
    if not registradas:
        return False
    leidas = {p for p in _norm(droga).split() if len(p) >= 4}
    return bool(leidas & {p for d in registradas for p in d.split() if len(p) >= 4})


def _identificar(texto_ocr: str, umbral: float) -> Identificacion:
    m = _modelos()
    tokens = texto_ocr.split()
    resultado = Identificacion()
    if not tokens:
        resultado.alertas.append("No se recibió texto para analizar")
        return resultado

    marcas_gaz, drogas_gaz = m["gazetteers"]
    features = sequence_features(
        [_limpiar_borde(t) for t in tokens], marcas_gaz, drogas_gaz
    )
    etiquetas = m["crf"].predict_single(features)
    marginales = m["crf"].predict_marginals_single(features)
    entidades = _extraer_entidades(tokens, etiquetas, marginales)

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
        dosis, formato_ok = normalizar_dosis(
            " ".join(_limpiar_borde(p) for p in palabras)
        )
        if formato_ok and conf_crf >= min(umbral, UMBRAL_DOSIS):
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


def _una_sola_marca(lecturas: list[tuple[Identificacion, str]]) -> bool:
    marcas = [
        {_norm(p) for p in r.marca.valor.split() if len(p) >= 3}
        for r, _ in lecturas
        if r.marca is not None and r.marca.valor is not None
    ]
    return all(a & b for a in marcas for b in marcas)


def _marca_y_droga_coherentes(marca: str | None, droga: str | None) -> bool:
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
    if not lecturas:
        return Identificacion(alertas=["No se recibió ninguna imagen"])
    if len(lecturas) == 1:
        return lecturas[0][0]

    fusionada = Identificacion()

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
    partes = [p.strip() for p in numero.split("/")]
    if len(partes) > 1 and all(partes):
        numero = ", ".join(partes[:-1]) + " y " + partes[-1]
    return _hablar_unidad(numero, unidad) or dosis


UMBRAL_LECTURA_CLARA = 70.0
PALABRA_LEGIBLE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}")


def marcar_lectura_clara(ident: Identificacion, texto: str, confianza_ocr: float) -> None:
    ident.lectura_clara = (
        confianza_ocr >= UMBRAL_LECTURA_CLARA and bool(PALABRA_LEGIBLE.search(texto))
    )


def _componer_mensaje(r: Identificacion) -> str:
    marca = r.marca.valor if r.marca and r.marca.valor else None
    droga = r.droga.valor if r.droga and r.droga.valor else None
    dosis = r.dosis.valor if r.dosis and r.dosis.valor else None

    if not (marca or droga or dosis):
        if r.descartados:
            consejo = (
                "Puede que no esté en el registro que uso, o que haga falta otra foto "
                "del frente."
                if r.lectura_clara
                else "Probá otra foto del frente, más cerca y con buena luz."
            )
            return (
                "Leí el envase, pero no pude confirmar el medicamento con seguridad, "
                f"así que no lo nombro para no equivocarme. {consejo}"
            )
        if r.lectura_clara:
            return (
                "Pude leer el envase, pero no reconozco el producto. Puede que no "
                "sea un medicamento o que no esté en el registro que uso."
            )
        return (
            "No pude leer el envase: la foto salió poco clara. Probá de nuevo "
            "enfocando el frente de la caja, con buena luz."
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

    # Lo que falta, agrupado por motivo y con una acción concreta para cada uno.
    por_motivo: dict[str, list[str]] = {}
    for campo, motivo in r.faltantes.items():
        por_motivo.setdefault(motivo, []).append(campo)
    if "no_registrado" in por_motivo:
        campos = por_motivo["no_registrado"]
        pronombre = "los" if len(campos) > 1 else ("la" if campos == ["marca"] else "lo")
        frases.append(
            f"Leí {_enumerar(campos, 'y')}, pero no figura en el registro de "
            f"medicamentos que uso, así que no {pronombre} nombro para no equivocarme."
        )
    if "no_esta" in por_motivo:
        frases.append(
            f"No encontré {_enumerar(por_motivo['no_esta'], 'ni')} en la foto: puede "
            "estar en otra cara de la caja. Sacá otra foto de ese lado."
        )
    if "dudoso" in por_motivo:
        campos = por_motivo["dudoso"]
        verbo = "se leyeron" if len(campos) > 1 else "se leyó"
        frases.append(
            f"{_enumerar(campos, 'y').capitalize()} no {verbo} con claridad. "
            "Probá otra foto más cerca y con buena luz."
        )
    return " ".join(frases)


NOMBRE_HABLADO = {"marca": "la marca", "droga": "el principio activo", "dosis": "la dosis"}


def _enumerar(campos: list[str], conjuncion: str) -> str:
    nombres = [NOMBRE_HABLADO[c] for c in campos]
    if len(nombres) == 1:
        return nombres[0]
    return ", ".join(nombres[:-1]) + f" {conjuncion} " + nombres[-1]


NUMERO_SOLO = re.compile(r"^\d+(?:[.,]\d+)?$")
DOSIS_REGISTRADA = re.compile(r"^(\d+(?:\.\d+)?)([a-z%]+)$")


def _dosis_junto_a_la_marca(
    resultado: Identificacion, tokens: list[str]
) -> str | None:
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

    palabras = {_norm(p).strip(".,;:()") for p in texto_ocr.split()}
    es_solido = bool(palabras & SOLIDOS_ORALES) and not palabras & NO_SOLIDOS
    es_no_solido = bool(palabras & NO_SOLIDOS) and not palabras & SOLIDOS_ORALES

    # 3a. Un comprimido o una cápsula nunca se dosifican en porcentaje.
    if unidad == "%" and es_solido:
        return False, (
            "La dosis leída es un porcentaje pero el envase es de "
            "comprimidos o cápsulas, volvé a intentar"
        )

    if unidad in ("g", "ml") and es_no_solido and not DENOMINADOR_RE.search(_norm(dosis)):
        return False, (
            "La cifra leída parece el contenido del envase y no la dosis, "
            "volvé a intentar"
        )
    return True, ""


def _ajustar_dosis_combinada(
    resultado: Identificacion, dosis: str, estado: str, mensaje: str
) -> tuple[str, str, str]:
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
