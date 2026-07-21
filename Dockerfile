# Imagen del backend de ALMA: API FastAPI + OCR (Tesseract) + modelos entrenados.
#
# Empaqueta todo lo necesario para servir la identificación de medicamentos, de
# modo que el despliegue sea reproducible en cualquier servidor sin instalar
# Tesseract ni las dependencias a mano.

FROM python:3.13-slim

# Dependencias de sistema:
# - tesseract-ocr + idioma español: el motor de OCR (no es un paquete de Python).
# - libglib2.0-0: requerida por opencv-python-headless.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-spa \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch en su rueda CPU-only: evita descargar las librerías de CUDA (~2 GB) que
# no se usan al servir en un servidor sin GPU.
RUN pip install --no-cache-dir torch==2.13.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Código fuente, modelos entrenados y los datos que el pipeline necesita en
# ejecución: el dataset maestro (validación de dosis) y los gazetteers.
COPY src/ ./src/
COPY models/crf_medicamentos.joblib ./models/crf_medicamentos.joblib
COPY models/clasificador_lexico/ ./models/clasificador_lexico/
COPY data/maestro/ ./data/maestro/
COPY data/gazetteers/ ./data/gazetteers/

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "alma_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
