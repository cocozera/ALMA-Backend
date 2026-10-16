from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'c3d8f15e7a20'
down_revision: Union[str, Sequence[str], None] = 'b7e2c41d9a10'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('usuarios', sa.Column('email_confirmado_en', sa.DateTime(timezone=True), nullable=True))
    op.create_table(
        'enlaces_email',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('usuario_id', sa.Integer(), nullable=False),
        sa.Column('tipo', sa.String(length=12), nullable=False),
        sa.Column('token_hash', sa.String(length=64), nullable=False),
        sa.Column('creado_en', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('expira_en', sa.DateTime(timezone=True), nullable=False),
        sa.Column('usado_en', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("tipo IN ('confirmar', 'contrasena')", name='ck_enlace_tipo'),
        sa.ForeignKeyConstraint(['usuario_id'], ['usuarios.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('token_hash'),
    )
    op.create_index(op.f('ix_enlaces_email_usuario_id'), 'enlaces_email', ['usuario_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_enlaces_email_usuario_id'), table_name='enlaces_email')
    op.drop_table('enlaces_email')
    op.drop_column('usuarios', 'email_confirmado_en')
