"""Sprint 4 testleri: tam özellik motoru, anti-leakage, iki aşamalı Hybrid LightGBM ve ablation."""

import copy

import numpy as np
import pytest

from superlig_predictor.core.config import get_settings
from superlig_predictor.features.engine import MatchFeatureBuilder, formation_archetype
from superlig_predictor.modeling.hybrid_lgbm import CONTEXT_FEATURE_COLS
from superlig_predictor.modeling.predictor import next_round, predict_round
from superlig_predictor.modeling.walk_forward import run_walk_forward


def test_formation_archetype_grouping():
    assert formation_archetype("4-2-3-1") == "back4"
    assert formation_archetype("3-4-2-1") == "back3"
    assert formation_archetype("5-3-2") == "back3"
    assert formation_archetype(None) == "unknown"


def test_feature_engine_produces_all_signal_groups(league_data):
    builder = MatchFeatureBuilder(league_data)
    rnd = next_round(league_data)
    season = get_settings().current_season
    fixture = league_data.league_matches[
        (league_data.league_matches["season"] == season) & (league_data.league_matches["round"] == rnd)
    ].iloc[0]

    feats = builder.build_for_match(int(fixture["home_id"]), int(fixture["away_id"]), fixture["kickoff"])
    for col in CONTEXT_FEATURE_COLS:
        assert col in feats, f"Eksik özellik: {col}"
        assert np.isfinite(feats[col]), f"Sonlu olmayan özellik: {col}={feats[col]}"
    assert 0.0 <= feats["home_xi_synergy"] <= 1.0
    assert 0.0 <= feats["home_lineup_stability"] <= 1.0
    assert feats["home_lineup_dropoff"] >= 0.0


def test_hybrid_model_no_future_leakage(league_data):
    """Gelecek maçların skorları, xG'leri ve sakatlıkları değiştirildiğinde 10. hafta hibrit tahmini değişmemeli."""
    round_number = 10
    original = predict_round(league_data, round_number, mode="hybrid")

    tampered = copy.deepcopy(league_data)
    season = get_settings().current_season
    m = tampered.matches
    future = (m["season"] == season) & (m["round"] >= round_number) & (m["competition"] == "TR_SL")
    m.loc[future, ["home_goals", "away_goals"]] = [8, 0]
    m.loc[future, ["home_xg", "away_xg"]] = [4.9, 0.1]

    # Gelecekteki oyuncu istatistiklerini de boz
    cutoff = m.loc[future, "kickoff"].min()
    pms_future = tampered.player_stats["kickoff"] >= cutoff
    tampered.player_stats.loc[pms_future, ["goals", "assists", "xg", "xa"]] = 9.0

    after = predict_round(tampered, round_number, mode="hybrid")
    for a, b in zip(original, after):
        np.testing.assert_allclose(a.probs_1x2, b.probs_1x2, rtol=1e-6, atol=1e-6)
        assert a.lambda_home == pytest.approx(b.lambda_home, rel=1e-6)
        assert a.lambda_away == pytest.approx(b.lambda_away, rel=1e-6)


def test_walk_forward_ablation_compare(league_data):
    result = run_walk_forward(league_data, start_round=1, mode="compare")
    summary = result.summary
    assert set(summary.index) == {"dixon_coles", "hybrid_lgbm", "market", "base"}
    # Her iki model de basit taban çizgisini yenmeli
    assert summary.loc["dixon_coles", "rps"] < summary.loc["base", "rps"]
    assert summary.loc["hybrid_lgbm", "rps"] < summary.loc["base", "rps"]
