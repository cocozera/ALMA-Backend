# Endpoints del usuario autenticado: perfil, preferencias, escaneos y guardados.

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alma_api.dependencias import usuario_actual
from alma_db import models, schemas
from alma_db.database import get_db
from alma_db.escaneos import resolver_medicamento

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
    # la propia base (ON DELETE CASCADE) y no solo en el ORM: preferencias,
    # escaneos, campos y guardados se van con el usuario aunque el borrado se
    # ejecute por fuera de la aplicación.
    db.delete(usuario)
    db.commit()


# --- Preferencias de accesibilidad ---

@router.get("/preferencias", response_model=schemas.PreferenciasResp)
def obtener_preferencias(usuario: models.Usuario = Depends(usuario_actual)):
    return usuario.preferencias


@router.put("/preferencias", response_model=schemas.PreferenciasResp)
def actualizar_preferencias(
    datos: schemas.PreferenciasReq,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
):
    prefs = usuario.preferencias
    prefs.velocidad_voz = datos.velocidad_voz
    prefs.idioma = datos.idioma
    prefs.tamano_texto = datos.tamano_texto
    db.commit()
    db.refresh(prefs)
    return prefs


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


# --- Medicamentos guardados ("mis medicamentos") ---

@router.get("/guardados", response_model=list[schemas.GuardadoResp])
def listar_guardados(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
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
    db: Session = Depends(get_db),
):
    if not datos.marca and not datos.droga:
        raise HTTPException(
            status_code=400, detail="Hay que indicar al menos la marca o la droga"
        )

    guardado = models.Guardado(
        usuario_id=usuario.id,
        medicamento_id=resolver_medicamento(db, datos.marca, datos.droga, datos.dosis),
        **datos.model_dump(),
    )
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
    db: Session = Depends(get_db),
):
    item = db.get(models.Guardado, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    db.delete(item)
    db.commit()
