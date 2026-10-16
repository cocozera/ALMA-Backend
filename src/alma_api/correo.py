# Envío de mails con la API de Resend. Sin clave configurada, el enlace se muestra en la consola.

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from html import escape

from alma_api.configuracion import PRODUCCION

log = logging.getLogger("alma.correo")

CLAVE = os.getenv("ALMA_RESEND_CLAVE", "").strip()
REMITENTE = os.getenv("ALMA_CORREO_REMITENTE", "ALMA <no-responder@alma-app.com.ar>")
URL_PUBLICA = os.getenv("ALMA_URL_PUBLICA", "http://localhost:8000").rstrip("/")
API = "https://api.resend.com/emails"


def enlace(ruta: str, token: str) -> str:
    return f"{URL_PUBLICA}{ruta}?token={token}"


def _html(saludo: str, texto: str, boton: str, url: str, pie: str) -> str:
    return f"""<!doctype html>
<html lang="es"><body style="margin:0;padding:24px;background:#ffffff;font-family:Arial,sans-serif;color:#10213a">
<h1 style="font-size:24px">{escape(saludo)}</h1>
<p style="font-size:18px;line-height:1.5">{escape(texto)}</p>
<p style="margin:32px 0"><a href="{escape(url)}" style="display:inline-block;background:#0077B6;color:#ffffff;font-size:20px;font-weight:bold;text-decoration:none;padding:16px 28px;border-radius:12px">{escape(boton)}</a></p>
<p style="font-size:16px;line-height:1.5">{escape(pie)}</p>
</body></html>"""


def enviar(para: str, asunto: str, saludo: str, texto: str, boton: str,
           url: str, pie: str) -> None:
    mensaje = {
        "from": REMITENTE,
        "to": [para],
        "subject": asunto,
        "html": _html(saludo, texto, boton, url, pie),
        "text": f"{saludo}\n\n{texto}\n\n{boton}: {url}\n\n{pie}\n",
    }
    if not CLAVE:
        # En producción el enlace no va a los logs porque sirve para entrar a la cuenta.
        if PRODUCCION:
            log.error("falta ALMA_RESEND_CLAVE, el mail no salió")
        else:
            print(f"[ALMA] mail sin enviar, falta ALMA_RESEND_CLAVE. {asunto}: {url}")
        return
    _mandar(mensaje)


def _mandar(mensaje: dict) -> None:
    pedido = urllib.request.Request(
        API, data=json.dumps(mensaje).encode(), method="POST",
        headers={
            "Authorization": f"Bearer {CLAVE}",
            "Content-Type": "application/json",
            "User-Agent": "alma-backend",
        },
    )
    try:
        with urllib.request.urlopen(pedido, timeout=10):
            pass
    except (urllib.error.URLError, TimeoutError) as e:
        log.error("no se pudo enviar el mail: %s", e)


def confirmar_email(para: str, nombre: str, token: str) -> None:
    enviar(
        para,
        asunto="Confirmá tu email de ALMA",
        saludo=f"Hola, {nombre}",
        texto="Gracias por crear tu cuenta de ALMA. Tocá el botón para confirmar "
              "que este email es tuyo.",
        boton="Confirmar mi email",
        url=enlace("/cuenta/confirmar", token),
        pie="El enlace sirve por 10 minutos. Si no creaste una cuenta en ALMA, "
            "ignorá este mensaje.",
    )


def cambiar_contrasena(para: str, nombre: str, token: str) -> None:
    enviar(
        para,
        asunto="Cambiar tu contraseña de ALMA",
        saludo=f"Hola, {nombre}",
        texto="Pediste cambiar la contraseña de tu cuenta de ALMA. Tocá el botón "
              "y escribí la nueva.",
        boton="Cambiar mi contraseña",
        url=enlace("/cuenta/contrasena", token),
        pie="El enlace sirve por 10 minutos y una sola vez. Si no lo pediste, "
            "ignorá este mensaje: tu contraseña sigue igual.",
    )
