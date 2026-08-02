"""Motor OCR alternativo basado en EasyOCR (deep learning, 100% local).

Experimento de la rama test-OCR: comparar la lectura de EasyOCR contra Tesseract
(alma_ocr/ocr.py) sobre el mismo conjunto de fotos y el mismo pipeline de
identificación, para ver si mejora la lectura de las marcas impresas como
logotipo estilizado (el cuello de botella actual).

A diferencia de Tesseract, EasyOCR usa redes neuronales (corre sobre el mismo
PyTorch del resto del proyecto) y no requиere servicios en la nube.

El lector se crea una sola vez (carga el modelo, ~64 MB la primera vez) y se
cachea a nivel de módulo.
"""

from __future__ import annotations

import numpy as np

from alma_model.pipeline import Identificacion, UMBRAL_DEFAULT, identificar
from alma_ocr.preprocesamiento import cargar, preprocesar

_reader = None


def _lector():
    """Carga perezosa del lector EasyOCR en español (una sola vez por proceso)."""
    global _reader
    if _reader is None:
        import easyocr

        _reader = easyocr.Reader(["es"], gpu=False)
    return _reader


def extraer_texto_easy(imagen: np.ndarray) -> tuple[str, float]:
    """Corre EasyOCR sobre una imagen. Devuelve (texto, confianza_media 0-100).

    Firma idéntica a alma_ocr.ocr.extraer_texto para que el pipeline y la
    evaluación sean intercambiables entre motores.
    """
    resultados = _lector().readtext(imagen, detail=1, paragraph=False)
    palabras, confianzas = [], []
    for _, texto, conf in resultados:
        texto = texto.strip()
        if texto:
            palabras.append(texto)
            confianzas.append(conf)
    texto = " ".join(palabras)
    # EasyOCR devuelve la confianza en 0-1; se lleva a 0-100 como Tesseract.
    confianza_media = float(np.mean(confianzas)) * 100 if confianzas else 0.0
    return texto, confianza_media


def identificar_desde_array_easy(
    imagen: np.ndarray,
    umbral: float = UMBRAL_DEFAULT,
    con_preprocesamiento: bool = True,
) -> tuple[Identificacion, str, float]:
    """Pipeline end-to-end usando EasyOCR como motor de lectura."""
    if con_preprocesamiento:
        imagen = preprocesar(imagen)
    texto, confianza_ocr = extraer_texto_easy(imagen)
    return identificar(texto, umbral), texto, confianza_ocr


def identificar_desde_imagen_easy(
    path,
    umbral: float = UMBRAL_DEFAULT,
    con_preprocesamiento: bool = True,
) -> tuple[Identificacion, str, float]:
    return identificar_desde_array_easy(cargar(path), umbral, con_preprocesamiento)
