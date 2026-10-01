# Despliegue en producción

Lista de verificación antes de poner el backend en un servidor real. Los puntos
marcados **(control automático)** los comprueba la propia API al arrancar con
`ALMA_ENTORNO=produccion`: si alguno sigue con su valor de desarrollo, se niega a
arrancar e informa todo lo que falta (ver `src/alma_api/configuracion.py`). El
resto depende de quien despliega.

## Variables de entorno

Con Docker Compose se definen en un archivo `.env` junto a `docker-compose.yml`
(que no debe subirse al repositorio):

```bash
ALMA_ENTORNO=produccion
ALMA_SECRET_KEY=<clave aleatoria, ver abajo>
ALMA_ORIGENES=https://app.dominio-de-alma
ALMA_DB_PASSWORD=<contraseña propia de la base>
```

| Variable | Desarrollo | Producción |
|---|---|---|
| `ALMA_ENTORNO` | `desarrollo` (por defecto) | `produccion` |
| `ALMA_SECRET_KEY` | clave conocida | aleatoria, 32 bytes o más **(control automático)** |
| `ALMA_ORIGENES` | `*` | dominios de la app, separados por coma **(control automático)** |
| `ALMA_DB_PASSWORD` / `DATABASE_URL` | `alma` | contraseña propia **(control automático)** |
| `ALMA_DEBUG_LOG` | opcional, `1` para diagnosticar | sin definir **(control automático)** |
| `ALMA_PERSISTIR` | `0` para probar sin base | `1` (por defecto) |

Para generar la clave de firma de los tokens:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

La contraseña de la base se inserta dentro de `DATABASE_URL`: conviene que use solo
letras, números, `-` y `_` (la salida del mismo comando cumple), porque `@`,
`/` o `:` romperían la URL.

Cambiar la clave invalida todas las sesiones abiertas: es esperable, las
personas usuarias vuelven a iniciar sesión.

## Datos sensibles

- [ ] **Registro de diagnóstico apagado** (control automático) y **borrado**:
  `data/debug/escaneos.jsonl` contiene texto OCR de pruebas, que es dato de
  salud. Desde que la base dejó de guardar ese texto, es el único lugar donde se
  conserva. Lo mismo para `data/uso_real/`, derivado de él. Ninguno de los dos
  entra en la imagen de Docker, pero no deben copiarse al servidor.
- [ ] **Retirar el módulo de diagnóstico** (`src/alma_api/debug_log.py` y el
  recorrido `GET /debug/escaneos`) cuando ya no haga falta para desarrollo.
  Mientras exista, el control automático impide activarlo en producción.
- [ ] La base no guarda imágenes ni texto OCR. Hay un test que lo verifica
  (`test_el_texto_ocr_no_se_guarda`).

## Base de datos

- [ ] Contraseña propia (control automático).
- [ ] El puerto de PostgreSQL no se expone fuera de la red de Docker (el
  `docker-compose.yml` actual no lo publica: mantenerlo así).
- [ ] Copias de seguridad del volumen `alma_pgdata`. Al ser datos de salud de
  terceros, las copias tienen las mismas exigencias de resguardo que la base.
- [ ] Las migraciones se aplican solas al arrancar el contenedor
  (`docker-entrypoint.sh`).

## Red

- [ ] HTTPS delante de la API (proxy inverso o el balanceador del proveedor). La
  API escucha en HTTP en el puerto 8000; los tokens y los datos de salud no
  deben viajar sin cifrar.
- [ ] CORS restringido al dominio de la app (control automático).
- [ ] Evaluar si `/docs` (documentación interactiva) y `GET /metricas` (agregadas,
  sin datos personales, sin sesión) deben quedar públicos.

## Verificación final

```bash
docker compose up --build
curl http://localhost:8000/salud
```

`/salud` debe responder `"entorno": "produccion"` y `"registro_debug": false`. Si
la API no arranca, el log del contenedor lista cada punto pendiente.

Verificado el 01-oct-2026 con Docker Desktop en la Mac de desarrollo: la imagen
se construye (2,5 GB en disco), la base arranca vacía y las migraciones se
aplican solas, `/salud` responde, una foto real se identifica con sesión y queda
en el historial sin texto OCR, el borrado de la cuenta deja la base en cero, y
con `ALMA_ENTORNO=produccion` y valores de desarrollo la API se niega a arrancar.
La primera identificación tarda unos 7 s (carga de modelos) y las siguientes
unos 5 s por foto, en CPU.

## Arquitectura del servidor

La imagen construida en una Mac con Apple Silicon es para **ARM64**. La mayoría
de los servidores en la nube (por ejemplo, Cloud Run o Compute Engine en Google
Cloud) son **x86-64 (amd64)**, y una imagen ARM no arranca ahí. Para subirla
hay que construirla para esa plataforma:

```bash
docker buildx build --platform linux/amd64 -t alma-backend:amd64 .
```

Requisitos mínimos orientativos del servidor: 2 vCPU y 4 GB de RAM (EasyOCR,
PyTorch y los modelos se cargan en memoria), más la base PostgreSQL.
