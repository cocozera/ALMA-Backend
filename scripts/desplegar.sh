#!/bin/sh
# Lo corre el servidor cada 2 minutos (systemd): si hay imagen nueva en el registro, la levanta.
set -e
cd "$(dirname "$0")/.."
git pull -q --ff-only
C="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
$C pull -q alma-api
$C up -d --remove-orphans 2>&1 | grep -v " Running$" || true
docker image prune -f >/dev/null
