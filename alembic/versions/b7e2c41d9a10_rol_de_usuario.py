from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'b7e2c41d9a10'
down_revision: Union[str, Sequence[str], None] = 'a4183304056b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('usuarios', sa.Column('rol', sa.String(length=10), server_default='usuario', nullable=False))
    op.create_check_constraint('ck_usuario_rol', 'usuarios', "rol IN ('usuario', 'admin')")


def downgrade() -> None:
    op.drop_constraint('ck_usuario_rol', 'usuarios', type_='check')
    op.drop_column('usuarios', 'rol')
