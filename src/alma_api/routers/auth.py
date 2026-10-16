# Endpoints de registro e inicio de sesión.

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from alma_api import correo, limites
from alma_api.dependencias import requiere_db, usuario_actual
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


ENLACE_VENCIDO = "El enlace ya no sirve. Puede que ya lo hayas usado o que haya vencido."


@router.post("/confirmar", status_code=204, summary="Confirmar el email con el enlace del mail")
def confirmar(datos: schemas.EnlaceReq, request: Request, db: Session = Depends(requiere_db)):
    limites.CAMBIO_CONTRASENA_IP.verificar(limites.ip(request))
    if not enlaces.confirmar_email(db, datos.token):
        raise HTTPException(status_code=410, detail=ENLACE_VENCIDO)


@router.post("/contrasena/vigente", response_model=schemas.EnlaceVigenteResp,
             summary="Saber si el enlace para cambiar la contraseña sigue sirviendo")
def contrasena_vigente(datos: schemas.EnlaceReq, request: Request,
                       db: Session = Depends(requiere_db)):
    limites.CAMBIO_CONTRASENA_IP.verificar(limites.ip(request))
    enlace = enlaces.vigente(db, datos.token, "contrasena")
    if enlace is None:
        raise HTTPException(status_code=410, detail=ENLACE_VENCIDO)
    # Quien tiene el enlace ya leyó ese correo; el email sirve para dejar listo el login.
    return schemas.EnlaceVigenteResp(email=enlace.usuario.email)


@router.post("/contrasena", status_code=204, summary="Elegir una contraseña nueva con el enlace del mail")
def nueva_contrasena(datos: schemas.NuevaContrasenaReq, request: Request,
                     db: Session = Depends(requiere_db)):
    limites.CAMBIO_CONTRASENA_IP.verificar(limites.ip(request))
    enlace = enlaces.vigente(db, datos.token, "contrasena")
    if enlace is None:
        raise HTTPException(status_code=410, detail=ENLACE_VENCIDO)
    enlaces.cambiar_contrasena(db, enlace, hash_password(datos.password))


@router.post("/renovar", response_model=schemas.TokenResp, summary="Renovar la sesión")
def renovar(usuario: models.Usuario = Depends(usuario_actual)):
    # La app lo llama al abrirse: mientras se use, la sesión no vence.
    return schemas.TokenResp(access_token=crear_token(usuario.id))
