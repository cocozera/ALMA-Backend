"""Endpoints del usuario autenticado: perfil, preferencias, historial y guardados."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from alma_api.dependencias import usuario_actual
from alma_db import models, schemas
from alma_db.database import get_db

router = APIRouter(prefix="/usuario", tags=["usuario"])


@router.get("/perfil", response_model=schemas.UsuarioResp, summary="Datos de la cuenta")
def perfil(usuario: models.Usuario = Depends(usuario_actual)):
    return usuario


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


# --- Historial de identificaciones ---

@router.get("/historial", response_model=list[schemas.HistorialResp])
def obtener_historial(
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
    limite: int = 50,
):
    return db.scalars(
        select(models.Historial)
        .where(models.Historial.usuario_id == usuario.id)
        .order_by(models.Historial.fecha.desc())
        .limit(min(limite, 200))
    ).all()


@router.delete("/historial/{item_id}", status_code=204)
def borrar_historial(
    item_id: int,
    usuario: models.Usuario = Depends(usuario_actual),
    db: Session = Depends(get_db),
):
    item = db.get(models.Historial, item_id)
    if item is None or item.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="No encontrado")
    db.delete(item)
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
    guardado = models.Guardado(usuario_id=usuario.id, **datos.model_dump())
    db.add(guardado)
    db.commit()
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
