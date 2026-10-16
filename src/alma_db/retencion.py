# Borrado automático: el historial a los 12 meses y los enlaces de mail vencidos.

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, or_
from sqlalchemy.orm import Session

from alma_db import models

DIAS_HISTORIAL = int(os.getenv("ALMA_RETENCION_DIAS", "365"))


def limpiar(db: Session, ahora: datetime | None = None) -> tuple[int, int]:
    # Devuelve cuántos escaneos y cuántos enlaces borró.
    ahora = ahora or datetime.now(timezone.utc)
    escaneos = db.execute(
        delete(models.Escaneo).where(
            models.Escaneo.fecha < ahora - timedelta(days=DIAS_HISTORIAL)
        )
    ).rowcount
    # Los enlaces vencidos no sirven para nada; los usados ya se borran al usarlos.
    enlaces = db.execute(
        delete(models.EnlaceEmail).where(
            or_(models.EnlaceEmail.expira_en < ahora, models.EnlaceEmail.usado_en.isnot(None))
        )
    ).rowcount
    db.commit()
    return escaneos, enlaces


def limpiar_ahora() -> tuple[int, int]:
    from alma_db.database import SessionLocal

    with SessionLocal() as db:
        return limpiar(db)
