"""Bir haftanın maçları için tahmin üretir (sızıntısız).

İki mod destekler:
- `dixon_coles`: Sprint 1 baz modeli (zaman ağırlıklı, prior destekli Dixon-Coles)
- `hybrid`: Sprint 4 iki aşamalı model (Dixon-Coles + Regularized Residual LightGBM + beraberlik kalibrasyonu)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.features.context import match_context_features
from superlig_predictor.features.data import LeagueData, history_before
from superlig_predictor.features.engine import MatchFeatureBuilder
from superlig_predictor.modeling.dixon_coles import DixonColesConfig, DixonColesModel, score_matrix
from superlig_predictor.modeling.hybrid_lgbm import HYBRID_MODEL_NAME, HybridGoalModel
from superlig_predictor.modeling.market import latest_market_probs
from superlig_predictor.modeling.metrics import MarketProbabilities, market_probabilities

MODEL_NAME = "dixon_coles_prior_xg_v1"


@dataclass
class MatchPrediction:
    match_id: int
    home_name: str
    away_name: str
    kickoff: pd.Timestamp
    lambda_home: float
    lambda_away: float
    probs: MarketProbabilities
    score_matrix: list[list[float]]      # 0-0 .. max_goals-max_goals
    market_probs: list[float] | None     # marjı temizlenmiş piyasa 1-X-2
    features: dict[str, float]
    model_name: str = MODEL_NAME

    @property
    def probs_1x2(self) -> np.ndarray:
        return np.array([self.probs.home, self.probs.draw, self.probs.away])


def dixon_coles_config(settings: Settings) -> DixonColesConfig:
    return DixonColesConfig(
        half_life_days=settings.dc_half_life_days,
        xg_weight=settings.xg_target_weight,
        prior_sd=settings.dc_prior_sd,
    )


def round_fixtures(data: LeagueData, season: str, round_number: int) -> pd.DataFrame:
    league = data.league_matches
    return league[(league["season"] == season) & (league["round"] == round_number)]


def predict_round(
    data: LeagueData,
    round_number: int,
    settings: Settings | None = None,
    *,
    mode: str = "hybrid",
    feature_builder: MatchFeatureBuilder | None = None,
) -> list[MatchPrediction]:
    settings = settings or get_settings()
    fixtures = round_fixtures(data, settings.current_season, round_number)
    if fixtures.empty:
        raise ValueError(f"{settings.current_season} sezonunda {round_number}. hafta bulunamadı.")

    # Haftanın ilk maçından önceki bilgiyle eğit: haftanın hiçbir sonucu modele sızamaz.
    as_of = fixtures["kickoff"].min()
    league = data.league_matches
    history = history_before(league[league["season"] == settings.current_season], as_of)
    team_ids = sorted(set(fixtures["home_id"]) | set(fixtures["away_id"]) | set(history["home_id"]))

    if mode == "hybrid":
        builder = feature_builder or MatchFeatureBuilder(data, settings)
        hybrid = HybridGoalModel(settings=settings).fit(data, history, as_of, team_ids, feature_builder=builder)
        dc = hybrid.dc_model
        assert dc is not None
        active_name = HYBRID_MODEL_NAME
    elif mode == "dixon_coles":
        builder = None
        hybrid = None
        dc = DixonColesModel(config=dixon_coles_config(settings)).fit(history, as_of, team_ids, data.priors)
        active_name = MODEL_NAME
    else:
        raise ValueError(f"Bilinmeyen tahmin modu: {mode}")

    predictions = []
    for fixture in fixtures.itertuples():
        if hybrid is not None and builder is not None:
            features = builder.build_for_match(int(fixture.home_id), int(fixture.away_id), fixture.kickoff, as_of=as_of)
            lam_h, lam_a, matrix = hybrid.predict_score_matrix(int(fixture.home_id), int(fixture.away_id), features)
            features["lgbm_blend_weight"] = round(hybrid.blend_weight, 4)
            features["draw_scale"] = round(hybrid.draw_scale, 4)
        else:
            lam_h, lam_a = dc.expected_goals(fixture.home_id, fixture.away_id)
            matrix = score_matrix(lam_h, lam_a, dc.rho)
            features = match_context_features(data.matches, fixture.home_id, fixture.away_id, fixture.kickoff)

        features.update(
            home_attack=dc.attack[fixture.home_id],
            home_defense=dc.defense[fixture.home_id],
            away_attack=dc.attack[fixture.away_id],
            away_defense=dc.defense[fixture.away_id],
            training_matches=dc.n_matches,
            rho=dc.rho,
        )
        predictions.append(
            MatchPrediction(
                match_id=int(fixture.match_id),
                home_name=data.team_names[fixture.home_id],
                away_name=data.team_names[fixture.away_id],
                kickoff=fixture.kickoff,
                lambda_home=lam_h,
                lambda_away=lam_a,
                probs=market_probabilities(matrix),
                score_matrix=np.round(matrix[: settings.max_goals + 1, : settings.max_goals + 1], 5).tolist(),
                market_probs=latest_market_probs(data.odds, int(fixture.match_id), fixture.kickoff),
                features={k: round(float(v), 4) for k, v in features.items()},
                model_name=active_name,
            )
        )
    return predictions


def next_round(data: LeagueData, settings: Settings | None = None) -> int:
    """Henüz oynanmamış maçı olan ilk hafta."""
    settings = settings or get_settings()
    league = data.league_matches
    pending = league[(league["season"] == settings.current_season) & (league["status"] == "scheduled")]
    if pending.empty:
        raise ValueError("Oynanmamış hafta kalmadı.")
    return int(pending["round"].min())
