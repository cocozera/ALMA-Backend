# ALMA Backend

Backend de A.L.M.A. (Asistente de Lectura de Medicamentos Accesible): identificación
autónoma de medicamentos a partir del texto OCR de sus envases.

## Pipeline

1. **Dataset maestro** (`src/alma_data/build_master_dataset.py`): unifica el Vademécum
   Nacional de Medicamentos y los dos listados de PAMI (farmacias y afiliados) en un
   único CSV normalizado y deduplicado.
2. **Modelo de clasificación** (`src/alma_model/`): CRF con etiquetado BIO que
   distingue `MARCA`, `DROGA` y `DOSIS` del ruido en el texto extraído por OCR.
3. **API** (próximamente): FastAPI que recibe la imagen/texto, corre OCR + modelo y
   devuelve la información estructurada del medicamento.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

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

Salida: `data/processed/medicamentos_master.csv` (~5.900 registros únicos) con esquema:

`nombre_comercial, principio_activo, dosis, forma, presentacion, laboratorio, fuentes`

La deduplicación es por `(nombre_comercial, principio_activo, dosis)` normalizados
(minúsculas, sin acentos). La dosis de los listados PAMI se extrae por regex de la
presentación (ej. `"16 mg comp.x 30"` → dosis `16 mg`, forma `comp.`).

## Modelo de clasificación

El entrenamiento se hace a mano desde el notebook (`jupyter lab` con el kernel
del `.venv`):

**`notebooks/01_entrenamiento_crf.ipynb`** — CRF (`sklearn-crfsuite`, L-BFGS,
c1=c2=0.1) con features léxicas, de forma, unidades de dosis y gazetteers, con
ventana de contexto ±2. Genera los datos de entrenamiento, entrena, evalúa
(nivel token y nivel entidad), grafica la matriz de confusión, muestra los pesos
aprendidos (interpretabilidad) y guarda el modelo + métricas.

Metodología:

- **Datos**: cada medicamento del maestro se convierte en secuencias sintéticas
  tipo-OCR (marca + droga + dosis mezcladas con lote, vencimiento, leyendas
  legales, laboratorio, códigos) con errores de OCR simulados: confusión O/0 y
  l/1, pérdida de tildes, tokens partidos ("Parace tamol") y fusionados ("500mg").
  Etiquetado BIO: `MARCA`, `DROGA`, `DOSIS`, `O` (`src/alma_model/generate_training_data.py`).
- **Partición**: 80/20 **por medicamento** — el test solo contiene medicamentos
  nunca vistos. Los gazetteers se construyen solo con train.
- **Métrica principal**: F1 a nivel entidad (seqeval) sobre medicamentos no vistos.
