from __future__ import annotations

from sqlalchemy.orm import Session

from alma_db.models import Escaneo, EscaneoCampo

TIPOS = ("marca", "droga", "dosis")


def registrar(
    db: Session,
    usuario_id: int,
    ident,
    cantidad_imagenes: int = 1,
) -> Escaneo:
    escaneo = Escaneo(
        usuario_id=usuario_id,
        nivel=ident.nivel,
        confiable=ident.confiable,
        cantidad_imagenes=cantidad_imagenes,
    )

    for tipo in TIPOS:
        campo = getattr(ident, tipo)
        if campo is None:
            continue
        escaneo.campos.append(EscaneoCampo(
            tipo=tipo,
            valor=campo.valor,
            confianza=min(max(campo.confianza, 0.0), 1.0),
            verificado=campo.verificado,
        ))

    db.add(escaneo)
    return escaneo
