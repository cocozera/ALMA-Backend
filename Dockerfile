# Imagen del backend de ALMA: API FastAPI + OCR (EasyOCR) + modelos entrenados.
#
# Empaqueta todo lo necesario para servir la identificación de medicamentos, de
# modo que el despliegue sea reproducible en cualquier servidor sin instalar
# dependencias a mano. El motor OCR es EasyOCR (deep learning), cuyo modelo se
# descarga durante el build para que el contenedor no necesite internet en
# tiempo de ejecución.

# Misma versión de Python que el entorno donde se entrenaron y evaluaron los
# modelos: el CRF se guardó con pickle (joblib) y conviene no cruzar versiones.
FROM python:3.14-slim

# Dependencias de sistema para OpenCV (opencv-python-headless):
# - libglib2.0-0 y libgl1: bibliotecas gráficas que OpenCV enlaza.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch y torchvision en sus ruedas CPU-only: evita descargar las librerías de
# CUDA (~2 GB) que no se usan al servir en un servidor sin GPU. torchvision es
# dependencia de EasyOCR.
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Pre-descarga del modelo de EasyOCR en español durante el build: queda dentro
# de la imagen, de modo que el primer request no dispare la descarga (~64 MB) ni
# requiera acceso a internet en producción.
RUN python -c "import easyocr; easyocr.Reader(['es'], gpu=False)"

# Código fuente, modelos entrenados y los datos que el pipeline necesita en
# ejecución: el dataset maestro (validación de dosis) y los gazetteers.
COPY src/ ./src/
COPY models/crf_medicamentos.joblib ./models/crf_medicamentos.joblib
COPY models/clasificador_lexico/ ./models/clasificador_lexico/
COPY data/maestro/ ./data/maestro/
COPY data/gazetteers/ ./data/gazetteers/

# Migraciones de la base: el esquema se versiona con Alembic y se aplica al
# arrancar el contenedor (ver docker-entrypoint.sh).
COPY alembic/ ./alembic/
COPY alembic.ini .
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

# Commit con el que se construyó la imagen; /salud lo informa para verificar despliegues.
ARG ALMA_VERSION=local
ENV ALMA_VERSION=$ALMA_VERSION
ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["./docker-entrypoint.sh"]
