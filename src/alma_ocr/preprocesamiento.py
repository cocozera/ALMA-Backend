"""Preprocesamiento de imágenes para OCR (sección 2.1.9 de la tesis).

Las fotos de cajas sacadas por los usuarios de ALMA llegan con problemas típicos:
baja resolución, ruido del sensor, iluminación despareja e inclinación. Cada paso
de esta etapa ataca uno de esos problemas para maximizar la calidad de lectura
del OCR:

1. Escala de grises: el color no aporta al reconocimiento de texto.
2. Redimensionado: Tesseract rinde mejor con texto de altura ~30 px; se escala la
   imagen a un ancho de trabajo estándar.
3. Reducción de ruido (fastNlMeansDenoising): suaviza el ruido del sensor sin
   perder bordes de letras.
4. Binarización adaptativa: separa texto del fondo aunque la iluminación no sea
   uniforme (sombras, brillos del envase).
5. Corrección de inclinación (deskew): endereza la imagen estimando el ángulo del
   texto.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ANCHO_TRABAJO = 1600


def cargar(path: str | Path) -> np.ndarray:
    imagen = cv2.imread(str(path))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    return imagen


def a_grises(imagen: np.ndarray) -> np.ndarray:
    if imagen.ndim == 2:
        return imagen
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def redimensionar(imagen: np.ndarray, ancho: int = ANCHO_TRABAJO) -> np.ndarray:
    alto_original, ancho_original = imagen.shape[:2]
    if ancho_original == ancho:
        return imagen
    escala = ancho / ancho_original
    # Ampliar con cúbica (suave), reducir con área (evita aliasing)
    interpolacion = cv2.INTER_CUBIC if escala > 1 else cv2.INTER_AREA
    return cv2.resize(imagen, (ancho, int(alto_original * escala)), interpolation=interpolacion)


def reducir_ruido(imagen: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(imagen, h=10)


def binarizar(imagen: np.ndarray) -> np.ndarray:
    """Binarización adaptativa: umbral local, robusta a iluminación despareja."""
    return cv2.adaptiveThreshold(
        imagen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def enderezar(imagen_binaria: np.ndarray) -> np.ndarray:
    """Corrige la inclinación estimando el ángulo del bloque de texto.

    Solo corrige ángulos chicos (±15°): más allá de eso el problema es el
    encuadre de la foto, y la app debe pedir una nueva captura.
    """
    invertida = cv2.bitwise_not(imagen_binaria)
    coords = cv2.findNonZero(invertida)
    if coords is None:
        return imagen_binaria
    angulo = cv2.minAreaRect(coords)[-1]
    if angulo > 45:
        angulo -= 90
    if abs(angulo) < 0.3 or abs(angulo) > 15:
        return imagen_binaria
    alto, ancho = imagen_binaria.shape[:2]
    matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
    return cv2.warpAffine(
        imagen_binaria, matriz, (ancho, alto),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def preprocesar(imagen: np.ndarray) -> np.ndarray:
    """Pipeline completo de preprocesamiento: BGR -> binaria enderezada."""
    imagen = a_grises(imagen)
    imagen = redimensionar(imagen)
    imagen = reducir_ruido(imagen)
    imagen = binarizar(imagen)
    return enderezar(imagen)
