#!/bin/sh
# Lo corre el servidor cada 2 minutos (systemd): si hay imagen nueva en el registro, la levanta.
set -e
cd "$(dirname "$0")/.."
C="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
URL="https://$(grep '^ALMA_DOMINIO=' .env | cut -d= -f2)/salud"

registrar() {
    gcloud logging write alma-despliegues "$2" --severity="$1" --quiet >/dev/null 2>&1 || true
    echo "$2"
}

version() {
    curl -s -m 10 "$URL" | sed -n 's/.*"version":"\([^"]*\)".*/\1/p'
}

trap 'registrar ERROR "Despliegue fallido: revisar con journalctl -u alma-desplegar en el servidor."' EXIT

caddy_antes=$(git rev-parse HEAD:Caddyfile)
git pull -q --ff-only
antes=$(docker inspect --format '{{.Image}}' "$($C ps -q alma-api)" 2>/dev/null || echo ninguna)
$C pull -q alma-api
$C up -d --remove-orphans 2>&1 | grep -v " Running$" || true
despues=$(docker inspect --format '{{.Image}}' "$($C ps -q alma-api)")

# Caddy lee el Caddyfile solo al arrancar.
if [ "$caddy_antes" != "$(git rev-parse HEAD:Caddyfile)" ]; then
    $C up -d --force-recreate caddy
    registrar NOTICE "Caddy reiniciado con el Caddyfile nuevo."
fi

if [ "$antes" != "$despues" ]; then
    i=0
    until [ -n "$(version)" ] || [ $i -ge 30 ]; do i=$((i + 1)); sleep 5; done
    v=$(version)
    if [ -n "$v" ]; then
        registrar NOTICE "Desplegada la versión ${v} (commit https://github.com/cocozera/ALMA-Backend/commit/${v})"
    else
        registrar ERROR "Se levantó una imagen nueva pero /salud no responde después de 150 s."
    fi
fi

docker image prune -f >/dev/null
trap - EXIT
