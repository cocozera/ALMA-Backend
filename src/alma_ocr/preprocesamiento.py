"""Preprocesamiento de imágenes para OCR (sección 2.1.9 de la tesis).

Las fotos de cajas sacadas por los usuarios de ALMA llegan con problemas típicos:
baja resolución, ruido del sensor, iluminación despareja e inclinación. Cada paso
de esta etapa ataca uno de esos problemas para maximizar la calidad de lectura
del OCR:

1. Recorte de la caja: se detecta el contorno más grande de la escena y se
   descarta el fondo (mesas, manos, objetos), que es puro ruido para el OCR.
2. Escala de grises: el color no aporta al reconocimiento de texto.
3. Redimensionado: Tesseract rinde mejor con texto de altura ~30 px; se escala la
   imagen a un ancho de trabajo estándar.
4. Reducción de ruido (fastNlMeansDenoising): suaviza el ruido del sensor sin
   perder bordes de letras.
5. Corrección de inclinación (deskew): endereza la imagen estimando el ángulo del
   texto.

Nota empírica (foto real de IBUPIRAC 600, jul 2026): la binarización adaptativa
DAÑA la lectura en cajas reales — los envases usan texto claro sobre fondos de
color y patrones decorativos que la binarización convierte en basura. Tesseract
rinde mejor recibiendo la imagen en escala de grises. `binarizar` queda
disponible para experimentación pero fuera del pipeline por defecto.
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


def recortar_caja(imagen: np.ndarray) -> np.ndarray:
    """Recorta la región de la caja: el contorno más grande de la escena.

    Si la detección no es confiable (contorno menor al 25% de la imagen), se
    devuelve la imagen completa: mejor OCR con ruido que perder la caja.
    """
    gris = a_grises(imagen)
    bordes = cv2.Canny(cv2.GaussianBlur(gris, (5, 5), 0), 50, 150)
    bordes = cv2.dilate(bordes, np.ones((9, 9), np.uint8))
    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return imagen
    x, y, w, h = cv2.boundingRect(max(contornos, key=cv2.contourArea))
    if (w * h) / (imagen.shape[0] * imagen.shape[1]) < 0.25:
        return imagen
    return imagen[y : y + h, x : x + w]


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


def enderezar(imagen_gris: np.ndarray) -> np.ndarray:
    """Corrige la inclinación estimando el ángulo del bloque de texto.

    El ángulo se estima sobre una binarización Otsu interna (solo para medir);
    la rotación se aplica sobre la imagen en grises. Solo corrige ángulos chicos
    (±15°): más allá de eso el problema es el encuadre, y la app debe pedir una
    nueva captura.
    """
    _, binaria = cv2.threshold(imagen_gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    invertida = cv2.bitwise_not(binaria)
    coords = cv2.findNonZero(invertida)
    if coords is None:
        return imagen_gris
    angulo = cv2.minAreaRect(coords)[-1]
    if angulo > 45:
        angulo -= 90
    if abs(angulo) < 0.3 or abs(angulo) > 15:
        return imagen_gris
    alto, ancho = imagen_gris.shape[:2]
    matriz = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
    return cv2.warpAffine(
        imagen_gris, matriz, (ancho, alto),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )


def preprocesar(imagen: np.ndarray) -> np.ndarray:
    """Pipeline completo de preprocesamiento: BGR -> grises recortada y enderezada."""
    imagen = recortar_caja(imagen)
    imagen = a_grises(imagen)
    imagen = redimensionar(imagen)
    imagen = reducir_ruido(imagen)
    return enderezar(imagen)
