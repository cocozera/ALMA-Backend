#!/bin/sh
# Arranque del contenedor de la API.
#
# El esquema de la base ya no se crea solo al levantar la aplicación: se aplica
# con Alembic, de forma explícita y versionada. Este script deja la base al día
# antes de servir el primer request.
set -e

if [ "${ALMA_PERSISTIR:-1}" = "0" ]; then
    echo "ALMA_PERSISTIR=0: modo sin persistencia, no se aplican migraciones."
else
    echo "Aplicando migraciones..."
    alembic upgrade head
fi

echo "Iniciando la API..."
# Detrás de Caddy: la IP real del cliente llega en X-Forwarded-For (para el límite de intentos).
exec uvicorn alma_api.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips "*"
