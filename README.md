# ALMA Backend

Backend de A.L.M.A. (Asistente de Lectura de Medicamentos Accesible): identificación
autónoma de medicamentos a partir del texto OCR de sus envases.

## Pipeline

1. **Dataset maestro** (`src/alma_data/build_master_dataset.py`): unifica el Vademécum
   Nacional de Medicamentos y los dos listados de PAMI (farmacias y afiliados) en un
   único CSV normalizado y deduplicado.
2. **Modelo de clasificación** (`src/alma_model/`): CRF con etiquetado BIO que
   distingue `MARCA`, `DROGA` y `DOSIS` del ruido en el texto extraído por OCR,
   más un clasificador de léxico que corrige las palabras dañadas por el OCR y
   reglas de validación contra el registro.
3. **OCR** (`src/alma_ocr/`): preprocesamiento con OpenCV + EasyOCR (español,
   deep learning). Tesseract queda disponible en el módulo para la comparación
   documentada en `notebooks/07_comparacion_ocr.ipynb`.
4. **API** (`src/alma_api/`): FastAPI que recibe la foto, corre OCR + modelos y
   devuelve la identificación estructurada del medicamento.

## API

```bash
PYTHONPATH=src .venv/bin/uvicorn alma_api.main:app --reload
```

- `GET /salud` — estado del servicio.
- `POST /identificar` — recibe una imagen (multipart, campo `imagen`) y devuelve
  marca, droga y dosis con sus confianzas y las alertas de relectura. Parámetros
  opcionales: `umbral` (0-1) y `preprocesar` (bool). Funciona con o sin sesión:
  con token válido, guarda el resultado en el historial del usuario.
- `POST /auth/registro`, `POST /auth/login` — cuentas de usuario (token JWT).
  El registro pide email, contraseña, nombre y apellido.
- `GET /usuario/perfil`, `GET/DELETE /usuario/escaneos`,
  `DELETE /usuario/cuenta` — datos del usuario autenticado.
- `POST/DELETE /usuario/escaneos/{id}/reporte` — el usuario avisa que una
  identificación estuvo mal y en qué dato (`marca`, `droga`, `dosis` o `todo`).
- `GET /metricas` — métricas agregadas de uso real (sin datos personales).
- Documentación interactiva en `http://localhost:8000/docs`.

## Base de datos

PostgreSQL 16, en desarrollo y en producción, con el esquema versionado con
Alembic. Guarda **solo datos de usuario**: el catálogo de medicamentos no es una
tabla, sigue siendo el CSV maestro que el pipeline lee en memoria. El diseño
completo y el porqué de esa separación están en
[`docs/modelo-datos.md`](docs/modelo-datos.md).

Con Docker no hay nada que hacer: el contenedor aplica las migraciones al
arrancar. Para trabajar en local:

```bash
brew install postgresql@16 && brew services start postgresql@16
createdb alma && psql -d postgres -c "CREATE ROLE alma LOGIN PASSWORD 'alma'"
```

```bash
export DATABASE_URL="postgresql+psycopg2://alma:alma@localhost:5432/alma"
alembic upgrade head   # crea o actualiza el esquema
```

Tras editar los modelos de `src/alma_db/models.py`:

```bash
alembic revision --autogenerate -m "descripción del cambio"
```

### Probar sin escribir en la base

Durante el desarrollo conviene poder usar fotos de ensayo sin dejarlas
registradas. Con `ALMA_PERSISTIR=0` la API no escribe **nada** en la base:

```bash
ALMA_PERSISTIR=0 PYTHONPATH=src .venv/bin/uvicorn alma_api.main:app --reload
```

`POST /identificar` responde igual (con o sin token, la identificación no
depende de la base) y los endpoints de cuenta e historial devuelven `503` con el
motivo. En ese modo tampoco hace falta que PostgreSQL esté levantado, así que
sirve además para correr el backend en una máquina sin base — por ejemplo, para
una demostración. `GET /salud` informa el modo en el campo `persistencia`.

### Privacidad

La base de datos **no almacena imágenes**: no hay columna donde ponerlas, la
foto se procesa en memoria y se descarta.

Tampoco guarda el **texto crudo del OCR**, que es dato de salud sensible
(Ley 25.326) y puede incluir el nombre del paciente. La columna
`escaneos.texto_ocr` existe pero queda siempre nula; un test lo verifica. La base
guarda solo el resultado estructurado, y `DELETE /usuario/cuenta` lo borra en
cascada. El razonamiento completo está en `docs/modelo-datos.md`.

```bash
curl -X POST http://localhost:8000/identificar -F "imagen=@caja.jpeg"
```

### Despliegue con Docker

El backend se empaqueta en un contenedor (incluye EasyOCR con su modelo en
español ya descargado durante el build), por lo que no hace falta instalar
dependencias del sistema a mano ni acceso a internet en tiempo de ejecución.
Requiere Docker Desktop (o equivalente); la base PostgreSQL se levanta junto con
la API y las migraciones se aplican solas:

```bash
docker compose up --build
```

La API queda en `http://localhost:8000`. Para detener todo: `docker compose down`
(los datos de la base se conservan en el volumen `alma_pgdata`). Ver `docs/arquitectura.md` para los
diagramas de arquitectura y flujo.

Antes de desplegar en un servidor real, seguir **[docs/despliegue.md](docs/despliegue.md)**.
Con `ALMA_ENTORNO=produccion` la API se niega a arrancar si queda algún valor de
desarrollo (clave de firma, CORS abierto, contraseña de la base o registro de
diagnóstico activo).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Tests

```bash
.venv/bin/python -m pytest
```

Corren en segundos y no usan el OCR (la API recibe un OCR simulado con textos
fijos). Cubren:

- **Reglas de la dosis** y **seguridad sanitaria** (`test_reglas_dosis.py`,
  `test_seguridad_dosis.py`): cada caso sale de una falla real documentada en
  `docs/HISTORIA.md` (el "3%" en cápsulas, el contenido del pomo, la dosis
  huérfana, "Losacor 50", etc.).
- **Multi-captura** (`test_fusion.py`) y **mensaje hablado** (`test_mensaje.py`).
- **Regresión sobre las 94 fotos reales** (`test_regresion_fotos.py`): corre el
  pipeline sobre el texto OCR cacheado y exige cero dosis incorrectas y que
  ningún campo pierda aciertos respecto de la línea base. Si un cambio mejora
  los números, se actualiza `LINEA_BASE` en ese archivo.
- **API** sin base (`test_api.py`) y contra PostgreSQL (`test_api_db.py`):
  cuentas, historial, aislamiento entre usuarios, reportes, métricas, borrado en
  cascada, restricciones de la base y migraciones al día con los modelos.

Los tests de base usan una base aparte, `alma_test`, que se vacía en cada
corrida (el código se niega a correr contra una base cuyo nombre no termine en
`_test`). Se crea una sola vez:

```bash
createdb -O alma alma_test
```

Sin PostgreSQL levantado, esos tests se saltean y el resto corre igual.

Los tests marcados `xfail` documentan fallas conocidas todavía sin corregir:
cuando alguien las arregla, el test pasa a fallar como aviso para quitarle la
marca.

## Dataset maestro

```bash
.venv/bin/python src/alma_data/build_master_dataset.py
```

Fuentes en `data/raw/` (Portal Nacional de Datos Abiertos / PAMI):

| Fuente | Archivo | Filas |
|---|---|---|
| Vademécum Nacional 2018 | `vademecum_2018.csv` | 59 |
| PAMI farmacias | `pami_farmacias.csv` | 8.390 |
| PAMI afiliados | `pami_afiliados.xlsx` | 8.390 |

## Pipeline de inferencia

`src/alma_model/pipeline.py` encadena los componentes entrenados: CRF (etiqueta
tokens con su confianza marginal) → clasificador de léxico (reconoce marca/droga
dañadas) → reglas determinísticas de dosis → decisión por campo con umbral de
confianza (default 0.70) y alertas de relectura.

```bash
PYTHONPATH=src .venv/bin/python -m alma_model.pipeline "TAFIROL Paracetam0l 500 mg"
```

## Estructura de datos

```
data/
  raw/            fuentes originales (Vademécum, PAMI farmacias, PAMI afiliados)
  maestro/        medicamentos_master.csv — dataset unificado y deduplicado
  entrenamiento/  train/test .conll, grupos por medicamento, variantes de ruido
  gazetteers/     vocabularios de marcas y drogas (features del CRF)
  resultados/     JSONs con métricas de cada notebook, para citar en la tesis
models/           modelos entrenados (CRF + corrector)
notebooks/        entrenamiento y experimentos (se corren a mano)
src/              lógica reutilizable que importan los notebooks
```

Salida del maestro: `data/maestro/medicamentos_master.csv` (~5.900 registros únicos) con esquema:

`nombre_comercial, principio_activo, dosis, forma, presentacion, laboratorio, fuentes`

La deduplicación es por `(nombre_comercial, principio_activo, dosis)` normalizados
(minúsculas, sin acentos). La dosis de los listados PAMI se extrae por regex de la
presentación (ej. `"16 mg comp.x 30"` → dosis `16 mg`, forma `comp.`).

## Modelo de clasificación

El entrenamiento se hace a mano desde el notebook (`jupyter lab` con el kernel
del `.venv`):

1. **`notebooks/01_entrenamiento_crf.ipynb`** — pipeline base: CRF
   (`sklearn-crfsuite`, L-BFGS) con features léxicas, de forma, unidades de dosis
   y gazetteers, con ventana de contexto ±2. Genera los datos de entrenamiento,
   entrena, evalúa (nivel token y nivel entidad), grafica la matriz de confusión,
   muestra los pesos aprendidos (interpretabilidad) y guarda el modelo + métricas.
2. **`notebooks/02_experimentos.ipynb`** — batería de experimentos (~30–60 min):
   búsqueda de hiperparámetros con CV agrupada por medicamento, validación
   cruzada de 5 folds (media ± desvío), curva de robustez al ruido OCR (0–40%),
   curva de aprendizaje y estudio de ablación. Entrena y guarda el modelo
   definitivo con la mejor configuración.
3. **`notebooks/03_corrector_ocr.ipynb`** — corrector post-OCR, enfoque
   generativo (seq2seq de caracteres con atención). Iteración documentada:
   logró seguridad total pero cobertura insuficiente (~6%), lo que motivó el
   rediseño del notebook 04. **La dosis nunca pasa por un modelo generativo**:
   solo normalización determinística + validación de patrón (`normalizar_dosis`).
4. **`notebooks/04_clasificador_lexico.ipynb`** — corrector post-OCR v3, el
   enfoque vigente: clasificador sobre vocabulario cerrado (encoder BiGRU de
   caracteres + softmax sobre las ~4.000 palabras del maestro). Aprende las
   distorsiones del OCR y no puede alucinar por construcción. Umbral de
   confianza elegido por curva de calibración (objetivo 95% de exactitud).

Metodología:

- **Datos**: cada medicamento del maestro se convierte en secuencias sintéticas
  tipo-OCR que simulan una caja argentina real: marca (a veces repetida en varias
  caras), droga, dosis, fórmula cualicuantitativa ("Cada comprimido contiene:
  paracetamol 500 mg"), clases terapéuticas como negativos difíciles, lote,
  vencimiento, leyendas legales, laboratorio, web, 0800, PVP, códigos y basura de
  logos; con errores de OCR simulados: confusión O/0 y l/1, pérdida de tildes,
  tokens partidos ("Parace tamol") y fusionados ("500mg"), y lecturas parciales.
  Etiquetado BIO: `MARCA`, `DROGA`, `DOSIS`, `O` (`src/alma_model/generate_training_data.py`).
- **Partición**: 80/20 **por medicamento** — el test solo contiene medicamentos
  nunca vistos. Los gazetteers se construyen solo con train.
- **Métrica principal**: F1 a nivel entidad (seqeval) sobre medicamentos no vistos.

## Evaluación

Los notebooks 05 a 11 miden el sistema completo sobre fotos y capturas reales.
Los resultados quedan en `data/resultados/`.

5. **`05_pipeline.ipynb`** — evaluación end-to-end sintética y efecto del umbral.
6. **`06_ocr_fotos.ipynb`** — identificación sobre las 94 fotos de
   `data/fotos/`, con partición dev/test.
7. **`07_comparacion_ocr.ipynb`** — Tesseract vs EasyOCR sobre las mismas fotos.
8. **`08_analisis_error.ipynb`** — caché del texto OCR, diagnóstico de en qué
   etapa se pierde cada campo y curvas de umbral.
9. **`09_holdout.ipynb`** — validación única sobre 24 envases no vistos.
10. **`10_confusiones_ocr.ipynb`** — perfil de errores de EasyOCR.
11. **`11_uso_real.ipynb`** — capturas hechas con la app (texto fuera del repo,
    en `data/uso_real/`).

El criterio de acierto es único y lo comparten los notebooks y los tests
(`src/alma_model/evaluacion.py`): marca por núcleo, droga y dosis exactas.

Resultado global (94 fotos + 51 capturas de uso real, umbral 0.50): **exactitud
94,0 %** sobre todo lo comunicado, cobertura 75,8 %, y **ninguna dosis
incorrecta**, igual que en los 24 envases no vistos. El detalle está en
`docs/HISTORIA.md`, secciones 21, 26 y 28 a 32.
