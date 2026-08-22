# Persistencia de una identificación: del resultado del pipeline a la base.
#
# Vive acá y no en el endpoint para que la API no tenga que conocer la forma de
# las tablas, y para poder probar el guardado sin levantar el servidor.
#
# PRIVACIDAD: la imagen no se persiste nunca. El texto crudo del OCR sí, para
# poder diagnosticar los escaneos que el usuario reporta como incorrectos (ver la
# advertencia en la cabecera de models.py).

from __future__ import annotations

from sqlalchemy.orm import Session

from alma_db.models import Escaneo, EscaneoCampo

TIPOS = ("marca", "droga", "dosis")


def registrar(
    db: Session,
    usuario_id: int,
    ident,
    cantidad_imagenes: int = 1,
    texto_ocr: str | None = None,
) -> Escaneo:
    # Guarda un escaneo con una fila por campo. No hace commit: lo decide quien
    # llama, para que el guardado entre en la misma transacción que el resto.
    #
    # "nivel" y "confiable" los calcula el pipeline y acá solo se copian: son
    # decisiones del modelo, no de la capa de datos, y duplicar la fórmula haría
    # que las dos versiones se separen en cuanto una cambie.
    escaneo = Escaneo(
        usuario_id=usuario_id,
        nivel=ident.nivel,
        confiable=ident.confiable,
        cantidad_imagenes=cantidad_imagenes,
        texto_ocr=texto_ocr,
    )

    for tipo in TIPOS:
        campo = getattr(ident, tipo)
        if campo is None:
            continue
        escaneo.campos.append(EscaneoCampo(
            tipo=tipo,
            valor=campo.valor,
            # La confianza se acota porque la columna tiene un CHECK 0..1 y un
            # redondeo hacia arriba en 1.0 haría fallar la inserción entera.
            confianza=min(max(campo.confianza, 0.0), 1.0),
            # El pipeline marca si el dato se pudo contrastar contra el registro
            # oficial. La marca y la droga lo están siempre por construcción; la
            # dosis puede quedar sin verificar.
            verificado=campo.verificado,
        ))

    db.add(escaneo)
    return escaneo
