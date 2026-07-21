"""Dependencias de FastAPI para autenticación por token JWT."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from alma_db import models
from alma_db.auth import leer_token
from alma_db.database import get_db

_bearer = HTTPBearer(auto_error=False)


def usuario_actual(
    cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> models.Usuario:
    """Exige un token válido. Usar en endpoints que requieren sesión."""
    if cred is None:
        raise HTTPException(status_code=401, detail="Se requiere autenticación")
    usuario_id = leer_token(cred.credentials)
    if usuario_id is None:
        raise HTTPException(status_code=401, detail="Token inválido o expirado")
    usuario = db.get(models.Usuario, usuario_id)
    if usuario is None:
        raise HTTPException(status_code=401, detail="Usuario no encontrado")
    return usuario


def usuario_opcional(
    cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> models.Usuario | None:
    """Devuelve el usuario si hay token válido, o None. Para endpoints que
    funcionan con o sin sesión (ej. /identificar: guarda historial si hay
    usuario, si no funciona igual de forma anónima)."""
    if cred is None:
        return None
    usuario_id = leer_token(cred.credentials)
    if usuario_id is None:
        return None
    return db.get(models.Usuario, usuario_id)
