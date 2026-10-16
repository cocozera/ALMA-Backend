# Páginas web que abren los enlaces del mail: confirmar el email y elegir una contraseña nueva.

from __future__ import annotations

from datetime import datetime, timezone
from html import escape

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from alma_api import limites
from alma_api.dependencias import requiere_db
from alma_db import enlaces, schemas
from alma_db.auth import hash_password

router = APIRouter(prefix="/cuenta", tags=["páginas de los mails"], include_in_schema=False)

ESTILO = """
:root { --fondo: #ffffff; --texto: #10213a; --suave: #3d4f66; --marca: #0077B6;
  --campo: #5C7999; --error: #B3242E; }
@media (prefers-color-scheme: dark) {
  :root { --fondo: #0d1726; --texto: #f2f5f9; --suave: #c5d0dd; --marca: #4cb3f0;
    --campo: #8fa7c2; --error: #ff8a8f; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--fondo); color: var(--texto);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
  font-size: 20px; line-height: 1.5; }
main { max-width: 34rem; margin: 0 auto; padding: 32px 16px 48px; }
h1 { font-size: 1.6em; line-height: 1.25; margin: 0 0 16px; }
p { margin: 0 0 16px; }
label { display: block; font-weight: 700; margin: 24px 0 8px; }
input[type=password], input[type=text] { width: 100%; font-size: 1.1em; padding: 14px 16px;
  border: 2px solid var(--campo); border-radius: 12px; background: var(--fondo);
  color: var(--texto); }
input:focus, button:focus { outline: 3px solid var(--marca); outline-offset: 3px; }
.ver { display: flex; align-items: center; gap: 12px; font-weight: 400; margin-top: 16px;
  min-height: 48px; }
.ver input { width: 28px; height: 28px; margin: 0; }
button { width: 100%; min-height: 56px; margin-top: 24px; font-size: 1.1em; font-weight: 700;
  color: #ffffff; background: var(--marca); border: 0; border-radius: 12px; cursor: pointer; }
.error { color: var(--error); font-weight: 700; }
.ayuda { color: var(--suave); }
"""

SCRIPT_VER = """
document.getElementById('ver').addEventListener('change', function (e) {
  document.getElementById('password').type = e.target.checked ? 'text' : 'password';
});
"""

ENLACE_VENCIDO_CONTRASENA = (
    "Este enlace ya no sirve. Puede que ya lo hayas usado o que haya pasado más de "
    "una hora. Pedí uno nuevo desde la app de ALMA, con el botón Olvidé mi contraseña."
)


def _pagina(titulo: str, cuerpo: str, script: str = "", estado: int = 200) -> HTMLResponse:
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta name="robots" content="noindex">
<title>{escape(titulo)} - ALMA</title>
<style>{ESTILO}</style>
</head>
<body>
<main>
{cuerpo}
</main>
{f"<script>{script}</script>" if script else ""}
</body>
</html>"""
    return HTMLResponse(html, status_code=estado, headers={"Cache-Control": "no-store"})


def _mensaje(titulo: str, *parrafos: str, estado: int = 200) -> HTMLResponse:
    texto = "\n".join(f"<p>{escape(p)}</p>" for p in parrafos)
    return _pagina(titulo, f"<h1>{escape(titulo)}</h1>\n{texto}", estado=estado)


def _formulario(token: str, error: str | None = None, estado: int = 200) -> HTMLResponse:
    minimo = schemas.LARGO_MINIMO_CONTRASENA
    aviso = f'<p class="error" id="error" role="alert">{escape(error)}</p>' if error else ""
    descripcion = "ayuda error" if error else "ayuda"
    cuerpo = f"""<h1>Nueva contraseña</h1>
<p>Escribí la contraseña nueva para tu cuenta de ALMA.</p>
{aviso}
<form method="post" action="/cuenta/contrasena">
<input type="hidden" name="token" value="{escape(token)}">
<label for="password">Contraseña nueva</label>
<p class="ayuda" id="ayuda">Tiene que tener al menos {minimo} caracteres.</p>
<input id="password" name="password" type="password" autocomplete="new-password"
  required minlength="{minimo}" maxlength="{schemas.LARGO_MAXIMO_CONTRASENA}"
  aria-describedby="{descripcion}" autofocus>
<label class="ver"><input type="checkbox" id="ver"> Mostrar la contraseña</label>
<button type="submit">Guardar la contraseña</button>
</form>"""
    return _pagina("Nueva contraseña", cuerpo, SCRIPT_VER, estado)


@router.get("/confirmar", response_class=HTMLResponse)
def confirmar(token: str = "", db: Session = Depends(requiere_db)):
    enlace = enlaces.vigente(db, token, "confirmar")
    if enlace is None:
        return _mensaje(
            "Este enlace ya no sirve",
            "Si ya confirmaste tu email, no tenés que hacer nada más.",
            "Si no, pedí un mail nuevo desde la app de ALMA, en Mi cuenta.",
            estado=410,
        )
    enlaces.usar(db, enlace)
    if enlace.usuario.email_confirmado_en is None:
        enlace.usuario.email_confirmado_en = datetime.now(timezone.utc)
    db.commit()
    return _mensaje(
        "Listo, tu email quedó confirmado",
        "Ya podés cerrar esta página y volver a la app de ALMA.",
    )


@router.get("/contrasena", response_class=HTMLResponse)
def formulario_contrasena(token: str = "", db: Session = Depends(requiere_db)):
    if enlaces.vigente(db, token, "contrasena") is None:
        return _mensaje("Este enlace ya no sirve", ENLACE_VENCIDO_CONTRASENA, estado=410)
    return _formulario(token)


@router.post("/contrasena", response_class=HTMLResponse)
def cambiar_contrasena(
    request: Request,
    token: str = Form(""),
    password: str = Form(""),
    db: Session = Depends(requiere_db),
):
    limites.CAMBIO_CONTRASENA_IP.verificar(limites.ip(request))
    enlace = enlaces.vigente(db, token, "contrasena")
    if enlace is None:
        return _mensaje("Este enlace ya no sirve", ENLACE_VENCIDO_CONTRASENA, estado=410)
    if len(password) < schemas.LARGO_MINIMO_CONTRASENA:
        return _formulario(
            token,
            f"La contraseña es muy corta. Tiene que tener al menos "
            f"{schemas.LARGO_MINIMO_CONTRASENA} caracteres.",
            estado=422,
        )
    if schemas.contrasena_demasiado_larga(password):
        return _formulario(token, "La contraseña es demasiado larga.", estado=422)
    usuario = enlace.usuario
    usuario.password_hash = hash_password(password)
    # Si recibió el mail, el email es suyo.
    if usuario.email_confirmado_en is None:
        usuario.email_confirmado_en = datetime.now(timezone.utc)
    enlaces.usar(db, enlace)
    db.commit()
    return _mensaje(
        "Listo, tu contraseña cambió",
        "Volvé a la app de ALMA e iniciá sesión con la contraseña nueva.",
    )
