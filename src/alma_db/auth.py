# Autenticación: hash de contraseñas (bcrypt) y tokens de sesión (JWT).

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

# En producción, definir ALMA_SECRET_KEY con un valor secreto y aleatorio.
SECRET_KEY = os.getenv("ALMA_SECRET_KEY", "dev-secret-cambiar-en-produccion")
ALGORITHM = "HS256"
# La app renueva el token cada vez que se abre: vence solo tras 60 días sin usarla.
EXPIRA_MINUTOS = 60 * 24 * 60


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verificar_password(password: str, hash_almacenado: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hash_almacenado.encode())
    except ValueError:
        return False


def crear_token(usuario_id: int) -> str:
    ahora = datetime.now(timezone.utc)
    payload = {
        "sub": str(usuario_id),
        "iat": int(ahora.timestamp()),
        # Milisegundos de emisión, para comparar con el último cambio de contraseña.
        "emi": int(ahora.timestamp() * 1000),
        "exp": ahora + timedelta(minutes=EXPIRA_MINUTOS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def leer_token(token: str) -> tuple[int, int] | None:
    # Devuelve el id de usuario y cuándo se emitió el token, o None si es inválido o venció.
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        emitido = payload.get("emi", int(payload.get("iat", 0)) * 1000)
        return int(payload["sub"]), int(emitido)
    except (jwt.InvalidTokenError, KeyError, ValueError, TypeError):
        return None


def sesion_vigente(usuario, emitido: int) -> bool:
    # Cambiar la contraseña cierra las sesiones abiertas antes.
    desde = usuario.sesiones_desde
    return desde is None or emitido > int(desde.timestamp() * 1000)
