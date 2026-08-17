# Endpoints del usuario autenticado: perfil, escaneos y guardados.

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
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
    # la propia base (ON DELETE CASCADE) y no solo en el ORM: escaneos, campos y
    # guardados se van con el usuario aunque el borrado se ejecute por fuera de
    # la aplicación.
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


@router.delete("/escaneos", status_code=204, summary="Vaciar el historial")
def vaciar_escaneos(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    db.execute(delete(models.Escaneo).where(models.Escaneo.usuario_id == usuario.id))
    db.commit()


# --- Medicamentos guardados ("mis medicamentos") ---

@router.get("/guardados", response_model=list[schemas.GuardadoResp])
def listar_guardados(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    return db.scalars(
        select(models.Guardado)
        .where(models.Guardado.usuario_id == usuario.id)
        .order_by(models.Guardado.creado_en.desc())
    ).all()


@router.post("/guardados", response_model=schemas.GuardadoResp, status_code=201)
def crear_guardado(
    datos: schemas.GuardadoReq,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    if not datos.marca and not datos.droga:
        raise HTTPException(
            status_code=400, detail="Hay que indicar al menos la marca o la droga"
        )

    guardado = models.Guardado(usuario_id=usuario.id, **datos.model_dump())
    db.add(guardado)
    try:
        db.commit()
    except IntegrityError:
        # Restricción uq_guardado_usuario_medicamento: ya lo tenía guardado.
        db.rollback()
        raise HTTPException(status_code=409, detail="Ya lo tenés en tus medicamentos")
    db.refresh(guardado)
    return guardado


@router.delete("/guardados/{item_id}", status_code=204)
def borrar_guardado(
    item_id: int,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    item = db.get(models.Guardado, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    db.delete(item)
    db.commit()
