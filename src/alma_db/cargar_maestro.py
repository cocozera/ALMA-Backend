# Carga del catálogo oficial de medicamentos en PostgreSQL.
#
# El maestro (data/maestro/medicamentos_master.csv) se arma en src/alma_data a
# partir del Vademécum Nacional y de PAMI, y crece mes a mes. Esta carga es
# INCREMENTAL e IDEMPOTENTE: corre un upsert sobre la clave natural
# (nombre_comercial, principio_activo, dosis), así que agregar el maestro del mes
# suma las filas nuevas, actualiza las que cambiaron y deja intactos los ids
# existentes. Nunca borra: los ids son referenciados por escaneos y guardados.
#
# Correr:  python -m alma_db.cargar_maestro
#          python -m alma_db.cargar_maestro --csv otra/ruta.csv
#
# Ojo: esto es carga de DATOS, no una migración de esquema. Los cambios de
# estructura van por Alembic; este script solo llena una tabla.

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sqlalchemy import func, literal_column, select
from sqlalchemy.dialects.postgresql import insert

from alma_db.database import SessionLocal
from alma_db.models import Medicamento

ROOT = Path(__file__).resolve().parents[2]
CSV_MAESTRO = ROOT / "data" / "maestro" / "medicamentos_master.csv"

COLUMNAS = (
    "nombre_comercial", "principio_activo", "dosis",
    "forma", "presentacion", "laboratorio", "fuentes",
)
# Se actualizan al reencontrar una fila; la clave natural nunca se toca.
ACTUALIZABLES = ("forma", "presentacion", "laboratorio", "fuentes")

LOTE = 1000


def _leer(ruta: Path) -> list[dict]:
    # El CSV trae cadenas vacías donde el registro no informa el dato; en la base
    # eso es NULL, no "". Importa para la clave natural: dos filas con dosis ""
    # y dosis NULL serían distintas y romperían la idempotencia.
    filas = []
    with ruta.open(encoding="utf-8", newline="") as f:
        for cruda in csv.DictReader(f):
            fila = {c: (cruda.get(c) or "").strip() or None for c in COLUMNAS}
            if not fila["nombre_comercial"] or not fila["principio_activo"]:
                continue  # sin clave natural no se puede insertar
            filas.append(fila)
    return filas


def cargar(ruta: Path = CSV_MAESTRO) -> dict:
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el maestro en {ruta}")

    filas = _leer(ruta)
    insertadas = actualizadas = 0

    with SessionLocal() as db:
        for i in range(0, len(filas), LOTE):
            lote = filas[i:i + LOTE]
            stmt = insert(Medicamento).values(lote)
            stmt = stmt.on_conflict_do_update(
                # Por nombre de restricción y no por columnas: la clave usa
                # NULLS NOT DISTINCT y la inferencia por columnas no la reconoce.
                constraint="uq_medicamento_natural",
                set_={c: getattr(stmt.excluded, c) for c in ACTUALIZABLES}
                | {"actualizado_en": func.now()},
            )
            # xmax vale 0 solo en las filas realmente insertadas; en las que
            # resolvieron por conflicto lleva el id de la transacción que las
            # actualizó. Es la forma de separar altas de modificaciones, que es
            # justo lo que interesa mirar en la actualización mensual.
            filas_afectadas = db.execute(
                stmt.returning(literal_column("(xmax = 0)"))
            ).scalars().all()
            insertadas += sum(filas_afectadas)
            actualizadas += len(filas_afectadas) - sum(filas_afectadas)
        db.commit()

        total = db.scalar(select(func.count()).select_from(Medicamento))

    return {
        "leidas": len(filas),
        "insertadas": insertadas,
        "actualizadas": actualizadas,
        "en_base": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Carga el maestro en PostgreSQL.")
    parser.add_argument("--csv", type=Path, default=CSV_MAESTRO)
    args = parser.parse_args()

    r = cargar(args.csv)
    print(f"Filas leídas del CSV : {r['leidas']}")
    print(f"  altas              : {r['insertadas']}")
    print(f"  actualizaciones    : {r['actualizadas']}")
    print(f"Medicamentos en base : {r['en_base']}")


if __name__ == "__main__":
    main()
