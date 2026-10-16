# Endpoints de registro e inicio de sesión.

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from alma_api import correo, limites
from alma_api.dependencias import requiere_db
from alma_db import enlaces, models, schemas
from alma_db.auth import crear_token, hash_password, verificar_password

router = APIRouter(prefix="/auth", tags=["autenticación"])


@router.post("/registro", response_model=schemas.TokenResp, summary="Crear cuenta")
def registro(datos: schemas.RegistroReq, request: Request, tareas: BackgroundTasks,
             db: Session = Depends(requiere_db)):
    limites.REGISTRO_IP.verificar(limites.ip(request))
    existe = db.scalar(select(models.Usuario).where(models.Usuario.email == datos.email))
    if existe:
        raise HTTPException(status_code=409, detail="Ese email ya está registrado")
    usuario = models.Usuario(
        email=datos.email,  # el esquema ya lo normalizó a minúsculas
        password_hash=hash_password(datos.password),
        nombre=datos.nombre,
        apellido=datos.apellido,
    )
    db.add(usuario)
    db.commit()
    db.refresh(usuario)
    token = enlaces.crear(db, usuario, "confirmar")
    tareas.add_task(correo.confirmar_email, usuario.email, usuario.nombre, token)
    return schemas.TokenResp(access_token=crear_token(usuario.id))


@router.post("/login", response_model=schemas.TokenResp, summary="Iniciar sesión")
def login(datos: schemas.LoginReq, request: Request, db: Session = Depends(requiere_db)):
    limites.LOGIN_IP.verificar(limites.ip(request))
    limites.LOGIN_EMAIL.verificar(datos.email)
    usuario = db.scalar(select(models.Usuario).where(models.Usuario.email == datos.email))
    if usuario is None or not verificar_password(datos.password, usuario.password_hash):
        raise HTTPException(status_code=401, detail="Email o contraseña incorrectos")
    return schemas.TokenResp(access_token=crear_token(usuario.id))


@router.post("/olvide", status_code=204, summary="Pedir el mail para cambiar la contraseña")
def olvide(datos: schemas.OlvideReq, request: Request, tareas: BackgroundTasks,
           db: Session = Depends(requiere_db)):
    # Responde igual exista o no la cuenta, para no revelar qué emails están registrados.
    limites.OLVIDE_IP.verificar(limites.ip(request))
    limites.OLVIDE_EMAIL.verificar(datos.email)
    usuario = db.scalar(select(models.Usuario).where(models.Usuario.email == datos.email))
    if usuario is not None:
        token = enlaces.crear(db, usuario, "contrasena")
        tareas.add_task(correo.cambiar_contrasena, usuario.email, usuario.nombre, token)
