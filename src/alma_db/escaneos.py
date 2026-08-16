# Persistencia de una identificación: del resultado del pipeline a la base.
#
# Vive acá y no en el endpoint para que la API no tenga que conocer la forma de
# las tablas, y para poder probar el guardado sin levantar el servidor.
#
# PRIVACIDAD: se guarda el resultado estructurado y nada más. El texto OCR crudo
# y la imagen no se persisten (ver cabecera de models.py).

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alma_db.models import Escaneo, EscaneoCampo, Medicamento

TIPOS = ("marca", "droga", "dosis")


def _valor(campo) -> str | None:
    return campo.valor if campo is not None else None


def _primera_palabra(columna):
    # El maestro guarda la marca con su presentación pegada ("IBUPIRAC 600 MG",
    # "IBUPIRAC SUSPENSION 4%") mientras que el pipeline devuelve el núcleo
    # ("IBUPIRAC"), así que la igualdad contra el nombre completo casi nunca da.
    # Comparar la primera palabra sigue siendo una igualdad exacta entre cadenas
    # -no una similitud- y por eso respeta la regla del proyecto de no usar
    # coincidencia aproximada en ninguna decisión.
    return func.split_part(func.lower(columna), " ", 1)


def resolver_medicamento(db: Session, marca, droga, dosis) -> int | None:
    # Vincula el resultado con una fila del catálogo. Solo devuelve un id cuando
    # queda UNA sola fila compatible: ante ambigüedad prefiere no vincular, para
    # no atribuirle al usuario una presentación que no escaneó.
    #
    # Devolver None es un caso esperado, no un error: hay medicamentos bien
    # leídos que no figuran en el registro (14 de 94 marcas del conjunto de
    # evaluación), y para esos el texto igual queda guardado en escaneo_campos.
    if not marca and not droga:
        return None

    base = select(Medicamento.id)
    if droga:
        base = base.where(func.lower(Medicamento.principio_activo) == droga.lower())

    if marca:
        criterios = [
            # Marcas de una sola palabra en el registro.
            func.lower(Medicamento.nombre_comercial) == marca.lower(),
            # Marcas con la presentación embebida en el nombre.
            _primera_palabra(Medicamento.nombre_comercial) == marca.lower(),
        ]
    else:
        criterios = [None]  # solo droga: la dosis tendrá que desempatar

    for criterio in criterios:
        consulta = base if criterio is None else base.where(criterio)

        ids = db.scalars(consulta.limit(2)).all()
        if len(ids) == 1:
            return ids[0]
        if len(ids) > 1 and dosis:
            # Varias presentaciones compatibles: la dosis desempata.
            ids = db.scalars(
                consulta.where(func.lower(Medicamento.dosis) == dosis.lower()).limit(2)
            ).all()
            if len(ids) == 1:
                return ids[0]
    return None


def registrar(db: Session, usuario_id: int, ident, cantidad_imagenes: int = 1) -> Escaneo:
    # Guarda un escaneo con una fila por campo. No hace commit: lo decide quien
    # llama, para que el guardado entre en la misma transacción que el resto.
    marca, droga, dosis = (_valor(getattr(ident, t, None)) for t in TIPOS)

    leidos = sum(v is not None for v in (marca, droga, dosis))
    nivel = "completo" if leidos == 3 else ("parcial" if leidos else "insuficiente")

    escaneo = Escaneo(
        usuario_id=usuario_id,
        nivel=nivel,
        confiable=ident.confiable,
        cantidad_imagenes=cantidad_imagenes,
        medicamento_id=resolver_medicamento(db, marca, droga, dosis),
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
