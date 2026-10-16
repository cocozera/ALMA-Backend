# Endpoints del usuario autenticado: perfil y escaneos.

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from alma_api import correo, limites
from alma_api.dependencias import requiere_db, usuario_actual
from alma_db import enlaces, models, schemas

router = APIRouter(prefix="/usuario", tags=["usuario"])


@router.get("/perfil", response_model=schemas.UsuarioResp, summary="Datos de la cuenta")
def perfil(usuario: models.Usuario = Depends(usuario_actual)):
    return schemas.UsuarioResp.desde(usuario)


@router.post("/confirmacion", status_code=204, summary="Reenviar el mail de confirmación")
def reenviar_confirmacion(
    tareas: BackgroundTasks,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    if usuario.email_confirmado_en is not None:
        return
    limites.REENVIO.verificar(str(usuario.id))
    token = enlaces.crear(db, usuario, "confirmar")
    tareas.add_task(correo.confirmar_email, usuario.email, usuario.nombre, token)


@router.delete("/cuenta", status_code=204, summary="Borrar la cuenta y todos sus datos")
def borrar_cuenta(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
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
    datos: schemas.ReporteReq | None = None,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
    item = db.get(models.Escaneo, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    item.reporte_campo = datos.campo if datos else "todo"
    item.reportado_en = datetime.now(timezone.utc)
    db.commit()


@router.delete("/escaneos/{item_id}/reporte", status_code=204,
               summary="Deshacer el reporte de un escaneo")
def deshacer_reporte(
    item_id: int,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(requiere_db),
):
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
