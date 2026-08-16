# Persistencia de una identificación: del resultado del pipeline a la base.
#
# Vive acá y no en el endpoint para que la API no tenga que conocer la forma de
# las tablas, y para poder probar el guardado sin levantar el servidor.
#
# PRIVACIDAD: se guarda el resultado estructurado y nada más. El texto OCR crudo
# y la imagen no se persisten (ver cabecera de models.py).

from __future__ import annotations

from sqlalchemy.orm import Session

from alma_db.models import Escaneo, EscaneoCampo

TIPOS = ("marca", "droga", "dosis")


def registrar(db: Session, usuario_id: int, ident, cantidad_imagenes: int = 1) -> Escaneo:
    # Guarda un escaneo con una fila por campo. No hace commit: lo decide quien
    # llama, para que el guardado entre en la misma transacción que el resto.
    valores = [
        campo.valor if campo is not None else None
        for campo in (getattr(ident, t, None) for t in TIPOS)
    ]
    leidos = sum(v is not None for v in valores)
    nivel = "completo" if leidos == 3 else ("parcial" if leidos else "insuficiente")

    escaneo = Escaneo(
        usuario_id=usuario_id,
        nivel=nivel,
        confiable=ident.confiable,
        cantidad_imagenes=cantidad_imagenes,
    )

    for tipo in TIPOS:
        campo = getattr(ident, tipo, None)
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
            verificado=getattr(campo, "verificado", True),
        ))

    db.add(escaneo)
    return escaneo
