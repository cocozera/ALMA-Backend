#!/bin/sh
# Arranque del contenedor de la API.
#
# El esquema de la base ya no se crea solo al levantar la aplicación: se aplica
# con Alembic, de forma explícita y versionada. Este script deja la base al día
# antes de servir el primer request.
set -e

echo "Aplicando migraciones..."
alembic upgrade head

# Carga incremental del catálogo oficial. Es idempotente (upsert sobre la clave
# natural), así que correrla en cada arranque no duplica nada: da de alta lo que
# falte y actualiza lo que haya cambiado.
echo "Cargando el catálogo de medicamentos..."
python -m alma_db.cargar_maestro

echo "Iniciando la API..."
exec uvicorn alma_api.main:app --host 0.0.0.0 --port 8000
