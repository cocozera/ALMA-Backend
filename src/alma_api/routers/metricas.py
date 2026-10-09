from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from alma_api.dependencias import requiere_admin, requiere_db
from alma_db import models

router = APIRouter(
    prefix="/metricas", tags=["metricas"], dependencies=[Depends(requiere_admin)]
)

TIPOS = ("marca", "droga", "dosis")
NIVELES = ("completo", "parcial", "insuficiente")
ZONA = ZoneInfo("America/Argentina/Buenos_Aires")
TOP_MARCAS = 10

ADVERTENCIA = (
    "Que un escaneo no tenga reporte no prueba que haya sido correcto: los "
    "porcentajes sin reporte son un máximo del acierto y los reportes, un "
    "mínimo del error."
)


def _porcentaje(parte: int, total: int) -> float:
    return round(100.0 * parte / total, 1) if total else 0.0


def _media(valores: list[float]) -> float | None:
    return round(sum(valores) / len(valores), 4) if valores else None


def _cantidad(parte: int, total: int) -> dict:
    return {"cantidad": parte, "pct": _porcentaje(parte, total)}


def _escaneos(db: Session, desde: date | None, hasta: date | None) -> list[models.Escaneo]:
    if desde and hasta and desde > hasta:
        raise HTTPException(status_code=422, detail="'desde' es posterior a 'hasta'")
    consulta = select(models.Escaneo).order_by(models.Escaneo.fecha.desc())
    if desde:
        consulta = consulta.where(
            models.Escaneo.fecha >= datetime.combine(desde, time.min, tzinfo=ZONA))
    if hasta:
        consulta = consulta.where(
            models.Escaneo.fecha < datetime.combine(hasta + timedelta(days=1), time.min, tzinfo=ZONA))
    return list(db.scalars(consulta).all())


def _campos(e: models.Escaneo) -> dict[str, models.EscaneoCampo]:
    return {c.tipo: c for c in e.campos}


def _reportado(e: models.Escaneo, tipo: str | None = None) -> bool:
    if e.reportado_en is None:
        return False
    return tipo is None or e.reporte_campo in (tipo, "todo")


def _confianza(e: models.Escaneo) -> float | None:
    return _media([c.confianza for c in e.campos if c.valor is not None])


def _semana(fecha: datetime) -> str:
    local = fecha.astimezone(ZONA).date()
    return (local - timedelta(days=local.weekday())).isoformat()


@router.get("", summary="Métricas de uso real (solo admin)")
def metricas(
    desde: date | None = Query(None, description="Primer día incluido (AAAA-MM-DD)"),
    hasta: date | None = Query(None, description="Último día incluido (AAAA-MM-DD)"),
    db: Session = Depends(requiere_db),
) -> dict:
    escaneos = _escaneos(db, desde, hasta)
    total = len(escaneos)
    reportados = [e for e in escaneos if _reportado(e)]
    sin_reporte = [e for e in escaneos if not _reportado(e)]

    por_campo = {}
    for tipo in TIPOS:
        leidos = [_campos(e)[tipo] for e in escaneos
                  if tipo in _campos(e) and _campos(e)[tipo].valor is not None]
        sin_reporte_tipo = sum(
            1 for e in escaneos
            if tipo in _campos(e) and _campos(e)[tipo].valor is not None
            and not _reportado(e, tipo)
        )
        por_campo[tipo] = {
            "cobertura_pct": _porcentaje(len(leidos), total),
            "confianza_media": _media([c.confianza for c in leidos]) or 0.0,
            "verificados_pct": _porcentaje(sum(c.verificado for c in leidos), len(leidos)),
            "leidos_sin_reporte": _cantidad(sin_reporte_tipo, total),
        }

    completos = [e for e in escaneos if e.nivel == "completo"]

    marcas_total: Counter[str] = Counter()
    marcas_reportadas: Counter[str] = Counter()
    for e in escaneos:
        marca = _campos(e).get("marca")
        if marca is None or marca.valor is None:
            continue
        marcas_total[marca.valor] += 1
        if _reportado(e):
            marcas_reportadas[marca.valor] += 1

    semanas: dict[str, list[models.Escaneo]] = defaultdict(list)
    for e in escaneos:
        semanas[_semana(e.fecha)].append(e)

    return {
        "periodo": {"desde": desde, "hasta": hasta},
        "total_escaneos": total,
        "resumen": {
            "completos_sin_reporte": _cantidad(
                sum(1 for e in completos if not _reportado(e)), total),
            "con_reporte": _cantidad(len(reportados), total),
        },
        "lectura": {
            "por_nivel": {
                n: _cantidad(sum(1 for e in escaneos if e.nivel == n), total)
                for n in NIVELES
            },
            "confiables_pct": _porcentaje(sum(e.confiable for e in escaneos), total),
        },
        "por_campo": por_campo,
        "reportes": {
            "total": len(reportados),
            "pct_sobre_escaneos": _porcentaje(len(reportados), total),
            "por_campo": {
                c: sum(1 for e in reportados if e.reporte_campo == c)
                for c in models.CAMPOS_REPORTE
            },
            "por_nivel": {
                n: sum(1 for e in reportados if e.nivel == n) for n in NIVELES
            },
        },
        "confianza_media": {
            "sin_reporte": _media([c for e in sin_reporte if (c := _confianza(e)) is not None]),
            "con_reporte": _media([c for e in reportados if (c := _confianza(e)) is not None]),
        },
        "marcas_mas_reportadas": [
            {
                "marca": marca,
                "reportes": n,
                "escaneos": marcas_total[marca],
                "pct": _porcentaje(n, marcas_total[marca]),
            }
            for marca, n in sorted(
                marcas_reportadas.items(), key=lambda kv: (-kv[1], kv[0])
            )[:TOP_MARCAS]
        ],
        "multicaptura": {
            "imagenes_por_escaneo": _media([e.cantidad_imagenes for e in escaneos]) or 0.0,
            "imagenes_por_escaneo_completo": _media([e.cantidad_imagenes for e in completos]) or 0.0,
        },
        "evolucion_semanal": [
            {
                "semana": semana,
                "escaneos": len(lista),
                "completos_pct": _porcentaje(
                    sum(1 for e in lista if e.nivel == "completo"), len(lista)),
                "reportados_pct": _porcentaje(
                    sum(1 for e in lista if _reportado(e)), len(lista)),
            }
            for semana, lista in sorted(semanas.items())
        ],
        "advertencia": ADVERTENCIA,
    }


@router.get("/reportes", summary="Escaneos reportados como incorrectos (solo admin)")
def reportes(
    desde: date | None = Query(None),
    hasta: date | None = Query(None),
    limite: int = Query(100, ge=1, le=500),
    db: Session = Depends(requiere_db),
) -> list[dict]:
    # Sin datos de la persona: solo lo que leyó la app y cuándo se reportó.
    reportados = [e for e in _escaneos(db, desde, hasta) if _reportado(e)][:limite]
    return [
        {
            "id": e.id,
            "fecha": e.fecha,
            "reportado_en": e.reportado_en,
            "reporte_campo": e.reporte_campo,
            "nivel": e.nivel,
            "confiable": e.confiable,
            "cantidad_imagenes": e.cantidad_imagenes,
            "campos": {
                tipo: {
                    "valor": c.valor,
                    "confianza": round(c.confianza, 4),
                    "verificado": c.verificado,
                }
                for tipo, c in _campos(e).items()
            },
        }
        for e in reportados
    ]
