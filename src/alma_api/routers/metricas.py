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
