# Dependencias de FastAPI para autenticación por token JWT.

from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from alma_db import models
from alma_db.auth import leer_token
from alma_db.database import get_db

_bearer = HTTPBearer(auto_error=False)

SIN_PERSISTENCIA = (
    "La API está corriendo sin persistencia (ALMA_PERSISTIR=0): las cuentas y el "
    "historial no están disponibles. La identificación de medicamentos funciona igual."
)


def requiere_db(db: Session | None = Depends(get_db)) -> Session:
    # Para los endpoints que no tienen sentido sin base. Devuelve 503 (servicio no
    # disponible) y no 500: no es un error, es un modo de ejecución elegido a
    # propósito, y el cliente se entera del motivo en vez de ver una traza.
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
    usuario_id = leer_token(cred.credentials)
    if usuario_id is None:
        raise HTTPException(status_code=401, detail="Token inválido o expirado")
    usuario = db.get(models.Usuario, usuario_id)
    if usuario is None:
        raise HTTPException(status_code=401, detail="Usuario no encontrado")
    return usuario


def usuario_opcional(
    cred: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session | None = Depends(get_db),
) -> models.Usuario | None:
    # Devuelve el usuario si hay token válido, o None. Para endpoints que
    # funcionan con o sin sesión: /identificar no puede exigir login.
    # Sin base no hay a quién buscar, así que el request sigue como anónimo.
    if cred is None or db is None:
        return None
    usuario_id = leer_token(cred.credentials)
    if usuario_id is None:
        return None
    return db.get(models.Usuario, usuario_id)
