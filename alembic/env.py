# Configuración de Alembic para ALMA.
#
# La URL de conexión NO se escribe en alembic.ini: se toma de alma_db.database,
# que la lee de la variable de entorno DATABASE_URL. Así la migración apunta
# siempre a la misma base que la API y no queda una contraseña en el repositorio.

from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context

# El código vive en src/ y no está instalado como paquete.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alma_db import models  # noqa: E402,F401  (registra las tablas en Base)
from alma_db.database import DATABASE_URL, Base, engine  # noqa: E402

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Detectar cambios de tipo y de valor por defecto, que Alembic ignora por
# defecto: sin esto, un VARCHAR(120) que pasa a VARCHAR(200) no aparecería en el
# autogenerate y la migración saldría vacía sin avisar.
_opciones = {"compare_type": True, "compare_server_default": True}


def run_migrations_offline() -> None:
    # Genera el SQL sin conectarse: alembic upgrade head --sql
    context.configure(
        url=DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **_opciones,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata, **_opciones
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
