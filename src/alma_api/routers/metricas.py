# Métricas de uso real del sistema.
#
# Para qué existe: las cifras de rendimiento del modelo (F1 del CRF, exactitud
# del clasificador, cobertura de dosis) se miden en laboratorio, sobre el
# conjunto de 94 envases con verdad conocida. Eso deja una pregunta sin
# responder: qué pasa cuando lo usa una persona, con su envase, su luz y su
# pulso. Este módulo la responde agregando lo que la propia aplicación ya
# registra en cada identificación.
#
# Todo lo que devuelve es AGREGADO: cuentas y promedios sobre el conjunto de
# escaneos. No expone ninguna fila individual ni nada que identifique a un
# usuario, por eso no exige sesión.
#
# Advertencia metodológica, importante para no sobreinterpretar estos números:
# la tasa de reportes es una COTA INFERIOR del error, no la tasa de error. Que
# un escaneo no esté reportado no significa que estuviera bien; puede que la
# persona no se haya molestado en reportarlo, o que —siendo el usuario ciego—
# ni siquiera se haya enterado de que el dato era incorrecto. Sirve para
# priorizar qué arreglar, no para afirmar un porcentaje de acierto.

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from alma_api.dependencias import requiere_db
from alma_db import models

router = APIRouter(prefix="/metricas", tags=["metricas"])

TIPOS = ("marca", "droga", "dosis")
VACIO = {"cobertura_pct": 0.0, "confianza_media": 0.0, "verificados_pct": 0.0}


def _porcentaje(parte: int, total: int) -> float:
    return round(100.0 * parte / total, 1) if total else 0.0


@router.get("", summary="Métricas de uso real")
def metricas(db: Session = Depends(requiere_db)) -> dict:
    total = db.scalar(select(func.count()).select_from(models.Escaneo)) or 0
    if total == 0:
        return {
            "total_escaneos": 0,
            "detalle": "Todavía no hay escaneos registrados.",
        }

    # --- Cuánto se pudo leer, y con cuánta certeza ---
    por_nivel = dict(
        db.execute(
            select(models.Escaneo.nivel, func.count())
            .group_by(models.Escaneo.nivel)
        ).all()
    )
    confiables = db.scalar(
        select(func.count()).select_from(models.Escaneo)
        .where(models.Escaneo.confiable.is_(True))
    ) or 0

    # --- Multi-captura: ¿hacen falta varias fotos para llegar a completo? ---
    imagenes_media = db.scalar(select(func.avg(models.Escaneo.cantidad_imagenes)))
    imagenes_media_completo = db.scalar(
        select(func.avg(models.Escaneo.cantidad_imagenes))
        .where(models.Escaneo.nivel == "completo")
    )

    # --- Comportamiento por campo ---
    # Cobertura = en cuántos escaneos ese dato se pudo comunicar (valor no nulo).
    # Es la métrica que se compara contra la de laboratorio.
    filas = db.execute(
        select(
            models.EscaneoCampo.tipo,
            func.count(),
            func.sum(case((models.EscaneoCampo.valor.isnot(None), 1), else_=0)),
            func.avg(models.EscaneoCampo.confianza),
            func.sum(case((models.EscaneoCampo.verificado.is_(True), 1), else_=0)),
        ).group_by(models.EscaneoCampo.tipo)
    ).all()

    por_campo = {}
    for tipo, n, con_valor, conf_media, verificados in filas:
        con_valor, verificados = int(con_valor or 0), int(verificados or 0)
        por_campo[tipo] = {
            "cobertura_pct": _porcentaje(con_valor, total),
            "confianza_media": round(float(conf_media or 0.0), 4),
            "verificados_pct": _porcentaje(verificados, n),
        }

    # --- Reportes del usuario (cota inferior del error) ---
    reportados = db.scalar(
        select(func.count()).select_from(models.Escaneo)
        .where(models.Escaneo.reportado_en.isnot(None))
    ) or 0
    reportes_por_campo = dict(
        db.execute(
            select(models.Escaneo.reporte_campo, func.count())
            .where(models.Escaneo.reporte_campo.isnot(None))
            .group_by(models.Escaneo.reporte_campo)
        ).all()
    )

    return {
        "total_escaneos": total,
        "lectura": {
            "por_nivel": {
                n: {"cantidad": por_nivel.get(n, 0),
                    "pct": _porcentaje(por_nivel.get(n, 0), total)}
                for n in ("completo", "parcial", "insuficiente")
            },
            "confiables_pct": _porcentaje(confiables, total),
        },
        "multicaptura": {
            "imagenes_por_escaneo": round(float(imagenes_media or 0), 2),
            "imagenes_por_escaneo_completo": round(float(imagenes_media_completo or 0), 2),
        },
        # Siempre los tres campos, con ceros si nunca se leyó ninguno: quien
        # consume esto no debería tener que distinguir "ausente" de "cero".
        "por_campo": {t: por_campo.get(t, VACIO) for t in TIPOS},
        "reportes": {
            "total": reportados,
            "pct_sobre_escaneos": _porcentaje(reportados, total),
            "por_campo": {c: reportes_por_campo.get(c, 0)
                          for c in ("marca", "droga", "dosis", "todo")},
            "advertencia": (
                "Cota inferior del error: la ausencia de reporte no implica que "
                "el resultado haya sido correcto."
            ),
        },
    }
