"""Autenticación: hash de contraseñas (bcrypt) y tokens de sesión (JWT).

Las contraseñas nunca se guardan en texto plano: se almacena solo su hash bcrypt.
El token JWT identifica al usuario en cada request sin volver a pedir contraseña.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

# En producción, definir ALMA_SECRET_KEY con un valor secreto y aleatorio.
SECRET_KEY = os.getenv("ALMA_SECRET_KEY", "dev-secret-cambiar-en-produccion")
ALGORITHM = "HS256"
EXPIRA_MINUTOS = 60 * 24 * 7  # 7 días


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verificar_password(password: str, hash_almacenado: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hash_almacenado.encode())
    except ValueError:
        return False


def crear_token(usuario_id: int) -> str:
    payload = {
        "sub": str(usuario_id),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=EXPIRA_MINUTOS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def leer_token(token: str) -> int | None:
    """Devuelve el id de usuario del token, o None si es inválido/expirado."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, ValueError):
        return None
