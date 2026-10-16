from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd91a4be6c3f2'
down_revision: Union[str, Sequence[str], None] = 'c3d8f15e7a20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('usuarios', sa.Column('sesiones_desde', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column('usuarios', 'sesiones_desde')
