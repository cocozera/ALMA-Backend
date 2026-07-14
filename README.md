# ALMA Backend

Backend de A.L.M.A. (Asistente de Lectura de Medicamentos Accesible): identificación
autónoma de medicamentos a partir del texto OCR de sus envases.

## Pipeline

1. **Dataset maestro** (`src/alma_data/build_master_dataset.py`): unifica el Vademécum
   Nacional de Medicamentos y los dos listados de PAMI (farmacias y afiliados) en un
   único CSV normalizado y deduplicado.
2. **Modelo de clasificación** (próximamente): CRF con etiquetado BIO que distingue
   `MARCA`, `DROGA` y `DOSIS` del ruido en el texto extraído por OCR.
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
