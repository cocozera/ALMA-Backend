# Endpoints del usuario autenticado: perfil y escaneos.

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from alma_api.dependencias import requiere_db, usuario_actual
from alma_db import models, schemas

router = APIRouter(prefix="/usuario", tags=["usuario"])


@router.get("/perfil", response_model=schemas.UsuarioResp, summary="Datos de la cuenta")
def perfil(usuario: models.Usuario = Depends(usuario_actual)):
    return usuario


@router.delete("/cuenta", status_code=204, summary="Borrar la cuenta y todos sus datos")
def borrar_cuenta(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    # Derecho de supresión (Ley 25.326). El borrado en cascada está definido en
    # la propia base (ON DELETE CASCADE) y no solo en el ORM: los escaneos y sus
    # campos se van con el usuario aunque el borrado se ejecute por fuera de la
    # aplicación.
    db.delete(usuario)
    db.commit()


# --- Historial de escaneos ---

@router.get("/escaneos", response_model=list[schemas.EscaneoResp],
            summary="Historial de identificaciones")
def listar_escaneos(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
    limite: int = Query(50, ge=1, le=200),
):
    escaneos = db.scalars(
        select(models.Escaneo)
        .where(models.Escaneo.usuario_id == usuario.id)
        .order_by(models.Escaneo.fecha.desc())
        .limit(limite)
    ).all()
    return [schemas.EscaneoResp.desde(e) for e in escaneos]


@router.delete("/escaneos/{item_id}", status_code=204)
def borrar_escaneo(
    item_id: int,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    item = db.get(models.Escaneo, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    db.delete(item)  # los campos se borran en cascada
    db.commit()


@router.post("/escaneos/{item_id}/reporte", status_code=204,
             summary="Reportar que un escaneo estuvo mal")
def reportar_escaneo(
    item_id: int,
    datos: schemas.ReporteReq,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    # El usuario avisa que la identificación fue incorrecta y en qué dato. Es la
    # única fuente de verdad de campo que tiene el sistema: sobre fotos reales no
    # hay etiqueta salvo que la persona la aporte.
    #
    # Es idempotente a propósito: volver a reportar el mismo escaneo actualiza el
    # campo señalado en vez de fallar. Tocar dos veces el botón no es un error del
    # usuario y no debería devolver uno.
    item = db.get(models.Escaneo, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    item.reporte_campo = datos.campo
    item.reportado_en = datetime.now(timezone.utc)
    db.commit()


@router.delete("/escaneos/{item_id}/reporte", status_code=204,
               summary="Deshacer el reporte de un escaneo")
def deshacer_reporte(
    item_id: int,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    # Si el usuario se equivocó al reportar, puede retirarlo: un reporte falso
    # ensucia la métrica igual que uno que falta.
    item = db.get(models.Escaneo, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    item.reporte_campo = None
    item.reportado_en = None
    db.commit()


@router.delete("/escaneos", status_code=204, summary="Vaciar el historial")
def vaciar_escaneos(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    db.execute(delete(models.Escaneo).where(models.Escaneo.usuario_id == usuario.id))
    db.commit()
