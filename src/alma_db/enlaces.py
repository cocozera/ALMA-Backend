# Enlaces de un solo uso para confirmar el email y cambiar la contraseña.

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from alma_db import models

# Los dos enlaces duran poco; si vence, se pide otro desde la app.
DURACION = {
    "confirmar": timedelta(minutes=10),
    "contrasena": timedelta(minutes=10),
}


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def crear(db: Session, usuario: models.Usuario, tipo: str) -> str:
    # Devuelve el token en claro para el mail; en la base queda solo el hash.
    ahora = datetime.now(timezone.utc)
    # Un enlace de contraseña nuevo borra los anteriores; los de confirmar siguen sirviendo todos.
    if tipo == "contrasena":
        _borrar(db, usuario.id, tipo)
    token = secrets.token_urlsafe(32)
    db.add(models.EnlaceEmail(
        usuario_id=usuario.id, tipo=tipo, token_hash=_hash(token),
        expira_en=ahora + DURACION[tipo],
    ))
    db.commit()
    return token


def vigente(db: Session, token: str, tipo: str) -> models.EnlaceEmail | None:
    enlace = db.scalar(select(models.EnlaceEmail).where(
        models.EnlaceEmail.token_hash == _hash(token),
        models.EnlaceEmail.tipo == tipo,
    ))
    if enlace is None or enlace.usado_en is not None:
        return None
    if enlace.expira_en <= datetime.now(timezone.utc):
        return None
    return enlace


def _borrar(db: Session, usuario_id: int, tipo: str) -> None:
    db.execute(delete(models.EnlaceEmail).where(
        models.EnlaceEmail.usuario_id == usuario_id,
        models.EnlaceEmail.tipo == tipo,
    ))


def usar(db: Session, enlace: models.EnlaceEmail) -> None:
    # Usado un enlace, se borran todos los de ese tipo: ninguno vuelve a servir.
    _borrar(db, enlace.usuario_id, enlace.tipo)


def confirmar_email(db: Session, token: str) -> bool:
    enlace = vigente(db, token, "confirmar")
    if enlace is None:
        return False
    usuario = enlace.usuario
    usar(db, enlace)
    if usuario.email_confirmado_en is None:
        usuario.email_confirmado_en = datetime.now(timezone.utc)
    db.commit()
    return True


def cambiar_contrasena(db: Session, enlace: models.EnlaceEmail, password_hash: str) -> None:
    usuario = enlace.usuario
    usuario.password_hash = password_hash
    usuario.sesiones_desde = datetime.now(timezone.utc)
    # Si recibió el mail, el email es suyo.
    if usuario.email_confirmado_en is None:
        usuario.email_confirmado_en = datetime.now(timezone.utc)
    usar(db, enlace)
    db.commit()
