# Dependencias de FastAPI para autenticación por token JWT.

from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from alma_db import models
from alma_db.auth import leer_token, sesion_vigente
from alma_db.database import get_db

_bearer = HTTPBearer(auto_error=False)

SIN_PERSISTENCIA = (
    "La API está corriendo sin persistencia (ALMA_PERSISTIR=0): las cuentas y el "
    "historial no están disponibles. La identificación de medicamentos funciona igual."
)


def requiere_db(db: Session | None = Depends(get_db)) -> Session:
    if db is None:
        raise HTTPException(status_code=503, detail=SIN_PERSISTENCIA)
    return db


def usuario_actual(
    cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(requiere_db),
) -> models.Usuario:
    # Exige un token válido. Usar en endpoints que requieren sesión.
    if cred is None:
        raise HTTPException(status_code=401, detail="Se requiere autenticación")
    leido = leer_token(cred.credentials)
    if leido is None:
        raise HTTPException(status_code=401, detail="Token inválido o expirado")
    usuario = db.get(models.Usuario, leido[0])
    if usuario is None:
        raise HTTPException(status_code=401, detail="Usuario no encontrado")
    if not sesion_vigente(usuario, leido[1]):
        raise HTTPException(status_code=401, detail="Token inválido o expirado")
    return usuario


def usuario_opcional(
    cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session | None = Depends(get_db),
) -> models.Usuario | None:
    if cred is None or db is None:
        return None
    leido = leer_token(cred.credentials)
    if leido is None:
        return None
    usuario = db.get(models.Usuario, leido[0])
    if usuario is None or not sesion_vigente(usuario, leido[1]):
        return None
    return usuario


def requiere_admin(usuario: models.Usuario = Depends(usuario_actual)) -> models.Usuario:
    if usuario.rol != "admin":
        raise HTTPException(status_code=403, detail="Solo para administradores")
    return usuario
