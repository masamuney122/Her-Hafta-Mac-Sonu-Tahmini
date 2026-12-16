from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from superlig_predictor.core.config import get_settings
from superlig_predictor.db.models import Base


def make_engine(url: str | None = None) -> Engine:
    return create_engine(url or get_settings().database_url)


def create_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """İşlem bloğu: hata olursa geri al, yoksa kaydet."""
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
