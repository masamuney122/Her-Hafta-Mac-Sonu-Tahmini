"""Seed veri ile uçtan uca testler + veri sızıntısı testi."""

import copy

import numpy as np
import pytest
from sqlalchemy import func, select

from superlig_predictor.core.config import get_settings
from superlig_predictor.db.models import Match, PlayerMatchStat, Prediction, Team
from superlig_predictor.db.session import session_scope
from superlig_predictor.features.context import match_context_features
from superlig_predictor.modeling.predictor import next_round, predict_round
from superlig_predictor.modeling.walk_forward import run_walk_forward
from superlig_predictor.pipelines.ingest import Ingestor
from superlig_predictor.pipelines.predict import save_predictions
from superlig_predictor.providers.mock_seed import SeedDataProvider


def test_seed_is_idempotent(engine):
    with session_scope(engine) as session:
        before = (session.scalar(select(func.count(Match.id))), session.scalar(select(func.count(PlayerMatchStat.id))))
        Ingestor(session, SeedDataProvider(seed=42)).run()
    with session_scope(engine) as session:
        after = (session.scalar(select(func.count(Match.id))), session.scalar(select(func.count(PlayerMatchStat.id))))
    assert before == after


def test_priors_exist_and_rank_big_teams_higher(engine):
    with session_scope(engine) as session:
        teams = {t.short_name: t for t in session.scalars(select(Team).where(Team.prior_attack.is_not(None)))}
    assert len(teams) == 18
    assert "ERZ" in teams                                   # yükselen takıma da prior verildi
    strength = {k: t.prior_attack - t.prior_defense for k, t in teams.items()}
    assert strength["GS"] > strength["ERZ"]
    assert strength["FB"] > strength["BOD"]


def test_next_round_and_prediction_saved(engine, league_data):
    round_number = next_round(league_data)
    assert round_number == 17
    predictions = predict_round(league_data, round_number)
    assert len(predictions) == 9
    for p in predictions:
        assert p.probs.home + p.probs.draw + p.probs.away == pytest.approx(1.0)
        assert p.market_probs is not None
    with session_scope(engine) as session:
        run_id = save_predictions(session, predictions, round_number)
        saved = session.scalar(select(func.count(Prediction.id)).where(Prediction.model_run_id == run_id))
    assert saved == 9


def test_rest_days_include_european_matches(league_data):
    matches = league_data.matches
    euro = matches[matches["competition"].isin(["UCL", "UEL", "UECL"])].iloc[0]
    team_id = euro["home_id"] if league_data.team_names[euro["home_id"]] in ("Galatasaray", "Fenerbahçe", "Beşiktaş",
                                                                              "Trabzonspor", "Başakşehir", "Samsunspor") \
        else euro["away_id"]
    league = league_data.league_matches
    next_league = league[(league["kickoff"] > euro["kickoff"])
                         & ((league["home_id"] == team_id) | (league["away_id"] == team_id))].iloc[0]
    features = match_context_features(matches, next_league["home_id"], next_league["away_id"], next_league["kickoff"])
    side = "home" if next_league["home_id"] == team_id else "away"
    expected = (next_league["kickoff"] - euro["kickoff"]).total_seconds() / 86400
    assert features[f"{side}_rest_days"] == pytest.approx(expected, abs=0.01)


def test_no_future_leakage(league_data):
    """10. hafta ve sonrasının sonuçlarını değiştirmek, 10. hafta tahminini değiştirmemeli."""
    round_number = 10
    original = predict_round(league_data, round_number)

    tampered = copy.deepcopy(league_data)
    m = tampered.matches
    season = get_settings().current_season
    future = (m["season"] == season) & (m["round"] >= round_number) & (m["competition"] == "TR_SL")
    m.loc[future, ["home_goals", "away_goals"]] = [9, 0]
    m.loc[future, ["home_xg", "away_xg"]] = [5.0, 0.1]
    after = predict_round(tampered, round_number)

    for a, b in zip(original, after):
        np.testing.assert_allclose(a.probs_1x2, b.probs_1x2)
        assert a.lambda_home == pytest.approx(b.lambda_home)


def test_walk_forward_report(league_data):
    result = run_walk_forward(league_data, start_round=1)
    summary = result.summary
    assert set(summary.index) == {"model", "market", "base"}
    assert summary.loc["model", "n"] == 16 * 9
    # Model, geçmiş frekanslardan oluşan basit taban çizgisini yenmeli.
    assert summary.loc["model", "rps"] < summary.loc["base", "rps"]
