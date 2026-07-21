"""Extracción de texto con Tesseract y conexión con el pipeline de identificación.

`extraer_texto` devuelve el texto plano y la confianza media que reporta el
propio Tesseract (0-100) — una señal adicional de calidad de captura que la app
puede usar para pedir otra foto antes siquiera de intentar identificar.

`identificar_desde_imagen` es el pipeline end-to-end del backend:
foto -> preprocesamiento (OpenCV) -> OCR (Tesseract) -> identificación
(CRF + clasificador + reglas de dosis).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytesseract

from alma_model.pipeline import Identificacion, UMBRAL_DEFAULT, identificar
from alma_ocr.preprocesamiento import cargar, preprocesar

# PSM 4: "columna de texto con líneas de tamaño variable". Las caras de una caja
# mezclan tipografías enormes (marca) con chicas (leyendas); en pruebas con fotos
# reales rindió muy por encima de psm 6 (bloque uniforme).
CONFIG_TESSERACT = "--psm 4"
IDIOMA = "spa"


def extraer_texto(imagen: np.ndarray) -> tuple[str, float]:
    """Corre Tesseract sobre una imagen (idealmente ya preprocesada).

    Devuelve (texto, confianza_media_tesseract) con la confianza en 0-100.
    """
    datos = pytesseract.image_to_data(
        imagen, lang=IDIOMA, config=CONFIG_TESSERACT,
        output_type=pytesseract.Output.DICT,
    )
    palabras, confianzas = [], []
    for palabra, conf in zip(datos["text"], datos["conf"]):
        palabra = palabra.strip()
        if palabra and float(conf) >= 0:  # conf -1 = bloques sin texto
            palabras.append(palabra)
            confianzas.append(float(conf))
    texto = " ".join(palabras)
    confianza_media = float(np.mean(confianzas)) if confianzas else 0.0
    return texto, confianza_media


def identificar_desde_imagen(
    path: str | Path,
    umbral: float = UMBRAL_DEFAULT,
    con_preprocesamiento: bool = True,
) -> tuple[Identificacion, str, float]:
    """Pipeline end-to-end: foto de la caja -> identificación del medicamento.

    Devuelve (identificacion, texto_ocr, confianza_ocr). `con_preprocesamiento`
    en False permite medir el aporte del preprocesamiento en la evaluación.
    """
    return identificar_desde_array(cargar(path), umbral, con_preprocesamiento)


def identificar_desde_array(
    imagen: np.ndarray,
    umbral: float = UMBRAL_DEFAULT,
    con_preprocesamiento: bool = True,
) -> tuple[Identificacion, str, float]:
    """Igual que identificar_desde_imagen pero desde una imagen ya en memoria
    (BGR de OpenCV). Lo usa la API, que recibe los bytes de la foto sin tocar
    disco."""
    if con_preprocesamiento:
        imagen = preprocesar(imagen)
    texto, confianza_ocr = extraer_texto(imagen)
    return identificar(texto, umbral), texto, confianza_ocr


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Uso: python -m alma_ocr.ocr <foto_de_caja.jpg>")
        raise SystemExit(1)
    resultado, texto, conf_ocr = identificar_desde_imagen(sys.argv[1])
    print(f"Texto OCR (confianza Tesseract {conf_ocr:.0f}/100):\n  {texto}\n")
    for nombre in ("marca", "droga", "dosis"):
        campo = getattr(resultado, nombre)
        if campo is None:
            print(f"  {nombre.upper():<6} -")
        elif campo.valor is None:
            print(f"  {nombre.upper():<6} RECHAZADA (conf {campo.confianza:.2f}, OCR: '{campo.texto_ocr}')")
        else:
            print(f"  {nombre.upper():<6} {campo.valor}  (conf {campo.confianza:.2f}, OCR: '{campo.texto_ocr}')")
    for alerta in resultado.alertas:
        print(f"  ALERTA: {alerta}")
