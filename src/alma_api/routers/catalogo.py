# Consulta del catálogo oficial de medicamentos.
#
# Es de solo lectura y público: no expone datos de ninguna persona, solo el
# registro derivado del Vademécum Nacional y de PAMI. Existe para que el
# medicamento_id que devuelven los escaneos y los guardados sea consultable.

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alma_db import models, schemas
from alma_db.database import get_db

router = APIRouter(prefix="/medicamentos", tags=["catálogo"])


@router.get("", response_model=list[schemas.MedicamentoResp],
            summary="Buscar en el catálogo")
def buscar(
    db: Session = Depends(get_db),
    texto: str = Query(..., min_length=3, description="Marca o principio activo"),
    limite: int = Query(20, ge=1, le=100),
):
    # Búsqueda por prefijo sobre marca o droga, sin distinguir mayúsculas ni
    # acentos de más: es para que la app ofrezca sugerencias, no para decidir
    # identificaciones (eso lo hace el pipeline, con coincidencia exacta).
    patron = f"{texto.lower()}%"
    return db.scalars(
        select(models.Medicamento)
        .where(
            func.lower(models.Medicamento.nombre_comercial).like(patron)
            | func.lower(models.Medicamento.principio_activo).like(patron)
        )
        .order_by(models.Medicamento.nombre_comercial)
        .limit(limite)
    ).all()


@router.get("/{medicamento_id}", response_model=schemas.MedicamentoResp,
            summary="Ficha de un medicamento")
def obtener(medicamento_id: int, db: Session = Depends(get_db)):
    medicamento = db.get(models.Medicamento, medicamento_id)
    if medicamento is None:
        raise HTTPException(status_code=404, detail="No encontrado")
    return medicamento
