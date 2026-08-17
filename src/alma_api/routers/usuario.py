# Endpoints del usuario autenticado: perfil y escaneos.

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from alma_api.dependencias import usuario_actual
from alma_db import models, schemas
from alma_db.database import get_db

router = APIRouter(prefix="/usuario", tags=["usuario"])


@router.get("/perfil", response_model=schemas.UsuarioResp, summary="Datos de la cuenta")
def perfil(usuario: models.Usuario = Depends(usuario_actual)):
    return usuario


@router.delete("/cuenta", status_code=204, summary="Borrar la cuenta y todos sus datos")
def borrar_cuenta(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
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
    db: Session = Depends(get_db),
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
    db: Session = Depends(get_db),
):
    item = db.get(models.Escaneo, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    db.delete(item)  # los campos se borran en cascada
    db.commit()


@router.delete("/escaneos", status_code=204, summary="Vaciar el historial")
def vaciar_escaneos(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
):
    db.execute(delete(models.Escaneo).where(models.Escaneo.usuario_id == usuario.id))
    db.commit()
