# Logs de operación: una línea por escaneo, sin texto OCR, medicamento ni usuario.

from __future__ import annotations

import logging
import sys

log = logging.getLogger("alma")


def configurar() -> None:
    if log.handlers:
        return
    manejador = logging.StreamHandler(sys.stdout)
    manejador.setFormatter(logging.Formatter("%(levelname)s [alma] %(message)s"))
    log.addHandler(manejador)
    log.setLevel(logging.INFO)


def escaneo(ident, *, fotos: int, segundos: float, con_cuenta: bool, guardado: bool) -> None:
    leidos = [t for t in ("marca", "droga", "dosis")
              if (c := getattr(ident, t)) is not None and c.valor is not None]
    confianzas = [getattr(ident, t).confianza for t in leidos]
    log.info(
        "escaneo estado=%s nivel=%s leidos=%s fotos=%d duracion=%.1fs "
        "seg_por_foto=%.1f confianza_min=%s cuenta=%s guardado=%s",
        ident.estado, ident.nivel, ",".join(leidos) or "-", fotos, segundos,
        segundos / fotos if fotos else 0.0,
        f"{min(confianzas):.2f}" if confianzas else "-",
        "si" if con_cuenta else "no", "si" if guardado else "no",
    )
