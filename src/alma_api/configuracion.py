# Configuración de despliegue: qué tiene que cambiar antes de producción.
#
# En desarrollo todo tiene un valor por defecto cómodo: una clave de firma
# conocida, CORS abierto, la contraseña "alma" en la base. Son seguros en la
# máquina de quien desarrolla e inaceptables en un servidor real, y nada impedía
# desplegarlos tal cual: la API arrancaba igual.
#
# Con ALMA_ENTORNO=produccion la API se NIEGA a arrancar si alguno sigue con su
# valor de desarrollo. Fallar al arrancar, con la lista completa de lo que falta,
# es preferible a descubrirlo con el servicio ya expuesto. En desarrollo (el
# valor por defecto) no cambia nada: solo se informa cuántos ajustes quedan.
#
# La lista completa, con cómo resolver cada punto, está en docs/despliegue.md.

from __future__ import annotations

import os

ENTORNO = os.getenv("ALMA_ENTORNO", "desarrollo").strip().lower()
PRODUCCION = ENTORNO == "produccion"

# Orígenes desde los que la app web puede llamar a la API, separados por coma.
# En desarrollo se permite cualquiera; en producción, solo el de la aplicación.
ORIGENES = [
    o.strip() for o in os.getenv("ALMA_ORIGENES", "*").split(",") if o.strip()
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
