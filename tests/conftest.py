import pytest

from superlig_predictor.db.session import create_schema, make_engine, session_scope
from superlig_predictor.features.data import load_league_data
from superlig_predictor.features.team_priors import update_team_priors
from superlig_predictor.pipelines.ingest import Ingestor
from superlig_predictor.providers.mock_seed import SeedDataProvider


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    """Testler hızlı olsun diye SQLite kullanır; şema PostgreSQL ile aynıdır."""
    db_path = tmp_path_factory.mktemp("db") / "test.db"
    engine = make_engine(f"sqlite:///{db_path}")
    create_schema(engine)
    with session_scope(engine) as session:
        Ingestor(session, SeedDataProvider(seed=42)).run()
        update_team_priors(session)
    return engine


@pytest.fixture(scope="session")
def league_data(engine):
    with session_scope(engine) as session:
        return load_league_data(session)
