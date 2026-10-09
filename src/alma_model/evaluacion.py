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
