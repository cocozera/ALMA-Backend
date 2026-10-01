# Comparación de una identificación contra la verdad de referencia.
#
# Un único lugar para el criterio de acierto, compartido por los tests de
# regresión y los notebooks de evaluación: si cada uno tuviera su copia, los
# números dejarían de ser comparables en cuanto una cambie.
#
# Criterios (los mismos del notebook 08):
#   - marca: por NÚCLEO. "BETNOVATE" acierta contra "BETNOVATE N": leer la marca
#     principal ya identifica el envase.
#   - droga y dosis: exactas, sin tildes ni mayúsculas, sin importar espacios.
#   - la verdad admite alternativas separadas por "|" (compuestos: leer
#     cualquiera de los principios activos es un acierto).
#
# Sirve solo para MEDIR, offline. Nada de esto interviene en una decisión del
# pipeline: ahí no hay comparación aproximada.

from __future__ import annotations

import re
import unicodedata

CAMPOS = ("marca", "droga", "dosis")


def norm(texto: str) -> str:
    texto = "".join(
        c for c in unicodedata.normalize("NFD", str(texto).lower())
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", texto.replace(",", ".")).strip()


def coincide(valor: str, verdad: str) -> bool:
    opciones = {norm(v) for v in verdad.split("|")}
    opciones |= {o.replace(" ", "") for o in opciones}
    return norm(valor) in opciones or norm(valor).replace(" ", "") in opciones


def coincide_nucleo(valor: str, verdad: str) -> bool:
    nv = norm(valor)
    for x in verdad.split("|"):
        nx = norm(x)
        if nv == nx or nx.startswith(nv + " ") or nv.startswith(nx + " "):
            return True
    return coincide(valor, verdad)


COMPARAR = {"marca": coincide_nucleo, "droga": coincide, "dosis": coincide}


def calificar(ident, verdad: dict[str, str]) -> dict[str, str]:
    # Resultado de cada campo de una identificación contra su verdad:
    #   "ok"         se comunicó y es correcto
    #   "mal"        se comunicó y es incorrecto
    #   "rechazo"    no se comunicó, pero el envase sí tenía el dato
    #   "sin_verdad" se comunicó algo y la verdad no tiene ese dato
    #   "nada"       ni se comunicó ni había dato
    salida = {}
    for campo in CAMPOS:
        leido = getattr(ident, campo)
        valor = leido.valor if leido is not None else None
        esperado = verdad.get(campo) or ""
        if valor is None:
            salida[campo] = "rechazo" if esperado else "nada"
        elif not esperado:
            salida[campo] = "sin_verdad"
        else:
            salida[campo] = "ok" if COMPARAR[campo](valor, esperado) else "mal"
    return salida


def resumir(calificaciones: list[dict[str, str]]) -> dict[str, dict]:
    # Cobertura y exactitud por campo sobre un conjunto de calificaciones.
    #   cobertura = comunicados correctos o incorrectos / casos con verdad
    #   exactitud = correctos / comunicados (con verdad)
    resumen = {}
    for campo in CAMPOS:
        cuenta = {k: 0 for k in ("ok", "mal", "rechazo", "sin_verdad", "nada")}
        for c in calificaciones:
            cuenta[c[campo]] += 1
        con_verdad = cuenta["ok"] + cuenta["mal"] + cuenta["rechazo"]
        comunicados = cuenta["ok"] + cuenta["mal"]
        resumen[campo] = {
            **cuenta,
            "n_con_verdad": con_verdad,
            "cobertura": round(comunicados / con_verdad, 3) if con_verdad else None,
            "exactitud": round(cuenta["ok"] / comunicados, 3) if comunicados else None,
        }
    return resumen
