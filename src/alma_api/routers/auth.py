# Endpoints de registro e inicio de sesión.

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from alma_db import models, schemas
from alma_db.auth import crear_token, hash_password, verificar_password
from alma_db.database import get_db

router = APIRouter(prefix="/auth", tags=["autenticación"])


@router.post("/registro", response_model=schemas.TokenResp, summary="Crear cuenta")
def registro(datos: schemas.RegistroReq, db: Session = Depends(get_db)):
    existe = db.scalar(select(models.Usuario).where(models.Usuario.email == datos.email))
    if existe:
        raise HTTPException(status_code=409, detail="Ese email ya está registrado")
    usuario = models.Usuario(
        email=datos.email,  # el esquema ya lo normalizó a minúsculas
        password_hash=hash_password(datos.password),
        nombre=datos.nombre,
        apellido=datos.apellido,
        preferencias=models.Preferencias(),  # preferencias por defecto
    )
    db.add(usuario)
    db.commit()
    db.refresh(usuario)
    return schemas.TokenResp(access_token=crear_token(usuario.id))


@router.post("/login", response_model=schemas.TokenResp, summary="Iniciar sesión")
def login(datos: schemas.LoginReq, db: Session = Depends(get_db)):
    usuario = db.scalar(select(models.Usuario).where(models.Usuario.email == datos.email))
    if usuario is None or not verificar_password(datos.password, usuario.password_hash):
        raise HTTPException(status_code=401, detail="Email o contraseña incorrectos")
    return schemas.TokenResp(access_token=crear_token(usuario.id))
