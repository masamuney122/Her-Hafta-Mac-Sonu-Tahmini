"""İlk şema: tüm tablolar.

Revision ID: 0001
"""
from alembic import op

from superlig_predictor.db.models import Base

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # İlk sürümde şema doğrudan ORM modellerinden oluşturulur.
    # Sonraki değişiklikler `alembic revision --autogenerate` ile eklenir.
    Base.metadata.create_all(op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(op.get_bind())
