#!/bin/sh
# Arranque del contenedor de la API.
#
# El esquema de la base ya no se crea solo al levantar la aplicación: se aplica
# con Alembic, de forma explícita y versionada. Este script deja la base al día
# antes de servir el primer request.
set -e

echo "Aplicando migraciones..."
alembic upgrade head

echo "Iniciando la API..."
exec uvicorn alma_api.main:app --host 0.0.0.0 --port 8000
