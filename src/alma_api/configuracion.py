from __future__ import annotations

import os

ENTORNO = os.getenv("ALMA_ENTORNO", "desarrollo").strip().lower()
PRODUCCION = ENTORNO == "produccion"

ORIGENES = [
    o.strip() for o in os.getenv("ALMA_ORIGENES", "*").split(",") if o.strip()
]

# Para que Android abra los enlaces del mail en la app y no en el navegador.
ANDROID_PAQUETE = os.getenv("ALMA_ANDROID_PAQUETE", "ar.uade.alma.alma_frontend")
ANDROID_HUELLAS = [
    h.strip() for h in os.getenv(
        "ALMA_ANDROID_HUELLAS",
        "51:D2:58:8F:70:8E:CE:80:1C:99:4C:23:24:D5:E9:B1:"
        "B4:7D:5D:50:27:FD:57:77:0B:80:28:89:AA:2E:CC:E5",
    ).split(",") if h.strip()
]

CLAVE_DE_DESARROLLO = "dev-secret-cambiar-en-produccion"
# HS256 firma con la clave: por debajo de 32 bytes es atacable por fuerza bruta.
LARGO_MINIMO_CLAVE = 32


def problemas_de_produccion() -> list[str]:
    # Lo que impide desplegar con seguridad. Cada mensaje dice qué hacer.
    from alma_api import debug_log
    from alma_db.auth import SECRET_KEY
    from alma_db.database import DATABASE_URL

    problemas = []
    if debug_log.ACTIVO:
        problemas.append(
            "ALMA_DEBUG_LOG=1: el registro de diagnóstico guarda texto OCR (dato "
            "de salud) en disco. Quitar la variable."
        )
    if SECRET_KEY == CLAVE_DE_DESARROLLO or len(SECRET_KEY.encode()) < LARGO_MINIMO_CLAVE:
        problemas.append(
            "ALMA_SECRET_KEY: usa la clave de desarrollo o tiene menos de "
            f"{LARGO_MINIMO_CLAVE} bytes. Generar una con: "
            "python -c \"import secrets; print(secrets.token_urlsafe(48))\""
        )
    if "*" in ORIGENES:
        problemas.append(
            "ALMA_ORIGENES: CORS abierto a cualquier origen. Definir el o los "
            "dominios de la aplicación, separados por coma."
        )
    if ":alma@" in DATABASE_URL:
        problemas.append(
            "DATABASE_URL: usa la contraseña de desarrollo de la base. Definir "
            "una propia (y la misma en POSTGRES_PASSWORD)."
        )
    return problemas


def verificar() -> None:
    # Se llama al arrancar la API.
    problemas = problemas_de_produccion()
    if PRODUCCION and problemas:
        detalle = "\n".join(f"  - {p}" for p in problemas)
        raise RuntimeError(
            "ALMA_ENTORNO=produccion pero la configuración no es apta para "
            f"producción:\n{detalle}\nVer docs/despliegue.md."
        )
    if not PRODUCCION and problemas:
        print(f"[ALMA] entorno de desarrollo: {len(problemas)} ajuste(s) pendiente(s) "
              "para producción (ver docs/despliegue.md).")
