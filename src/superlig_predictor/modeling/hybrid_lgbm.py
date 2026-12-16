"""İki Aşamalı Hibrit Gol Tahmin Modeli: Dixon-Coles + Regularized Residual LightGBM.

Mimari:
1. Aşama (Baz): Zaman ağırlıklı, sezon başı prior'lı Dixon-Coles modeli -> (lambda_H_base, lambda_A_base, rho).
2. Aşama (Residual LightGBM): Yeterli maç biriktiğinde (`lgbm_min_train_matches`),
   sığ ve ağır regularize edilmiş iki LightGBM Poisson regresörü
   (`init_score = log(lambda_base)`) yalnızca bağlamsal özniteliklerden
   (dinlenme farkı, olasılıksal lineup drop-off, dizilim eşleşmesi, ilk 11 sinerjisi,
   iç/dış saha dinamik xG ve bitiricilik sapması) artık düzeltme öğrenir.
3. Örneklem duyarlı harman: Maç sayısı azken ağırlık Dixon-Coles'tadır; sezon
   ilerledikçe LightGBM düzeltmesinin ağırlığı yumuşak biçimde artar (overfitting önleme).
4. Beraberlik kalibrasyonu: Dixon-Coles skor matrisinin köşegen (beraberlik) ağırlığı,
   yalnızca geçmiş bitmiş maçların gerçek beraberlik oranına göre hafifçe kalibre edilir.
"""

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.features.data import LeagueData
from superlig_predictor.features.engine import MatchFeatureBuilder
from superlig_predictor.modeling.dixon_coles import DixonColesConfig, DixonColesModel, score_matrix

HYBRID_MODEL_NAME = "hybrid_dc_lgbm_v1"

# LightGBM residual modelinin kullanacağı bağlamsal öznitelikler (sabit sıra)
CONTEXT_FEATURE_COLS = [
    "rest_days_diff",
    "home_matches_last_14d",
    "away_matches_last_14d",
    "home_venue_xg_for",
    "home_venue_xg_against",
    "away_venue_xg_for",
    "away_venue_xg_against",
    "home_finishing_delta",
    "away_finishing_delta",
    "home_recent5_ppg",
    "away_recent5_ppg",
    "recent5_ppg_diff",
    "recent5_gd_diff",
    "formation_matchup_xg_diff",
    "formation_matchup_win_rate",
    "home_formation_deviation",
    "away_formation_deviation",
    "xi_form_diff",
    "home_out_of_pos_ratio",
    "away_out_of_pos_ratio",
    "home_lineup_dropoff",
    "away_lineup_dropoff",
    "dropoff_diff",
    "home_xi_synergy",
    "away_xi_synergy",
    "home_lineup_stability",
    "away_lineup_stability",
]

MAX_LOG_RESIDUAL = 0.25


def _lgbm_params(seed: int = 42) -> dict:
    return {
        "objective": "poisson",
        "boosting_type": "gbdt",
        "max_depth": 2,
        "num_leaves": 4,
        "min_child_samples": 20,
        "learning_rate": 0.04,
        "n_estimators": 35,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 15.0,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }


@dataclass
class HybridGoalModel:
    settings: Settings = field(default_factory=get_settings)
    dc_model: DixonColesModel | None = None
    home_booster: lgb.LGBMRegressor | None = None
    away_booster: lgb.LGBMRegressor | None = None
    blend_weight: float = 0.0
    draw_scale: float = 1.0

    def fit(
        self,
        data: LeagueData,
        history: pd.DataFrame,
        as_of: pd.Timestamp,
        team_ids: list[int],
        feature_builder: MatchFeatureBuilder | None = None,
    ) -> "HybridGoalModel":
        cfg = DixonColesConfig(
            half_life_days=self.settings.dc_half_life_days,
            xg_weight=self.settings.xg_target_weight,
            prior_sd=self.settings.dc_prior_sd,
        )
        self.dc_model = DixonColesModel(config=cfg).fit(history, as_of, team_ids, data.priors)
        self.home_booster = None
        self.away_booster = None
        self.blend_weight = 0.0
        self.draw_scale = self._calibrate_draw_scale(history)

        n_train = len(history)
        if n_train < self.settings.lgbm_min_train_matches:
            return self

        builder = feature_builder or MatchFeatureBuilder(data, self.settings)
        rows = []
        base_h_list = []
        base_a_list = []
        for m in history.itertuples():
            rows.append(builder.build_for_match(int(m.home_id), int(m.away_id), m.kickoff))
            lh, la = self.dc_model.expected_goals(int(m.home_id), int(m.away_id))
            base_h_list.append(lh)
            base_a_list.append(la)

        X = pd.DataFrame(rows)[CONTEXT_FEATURE_COLS].fillna(0.0)
        init_h = np.log(np.clip(base_h_list, 0.15, 6.0))
        init_a = np.log(np.clip(base_a_list, 0.15, 6.0))

        # Hedef: 0.65 * xG + 0.35 * gol (xG eksikse gol)
        w = self.settings.xg_target_weight
        gh = history["home_goals"].to_numpy(dtype=float)
        ga = history["away_goals"].to_numpy(dtype=float)
        xgh = history["home_xg"].to_numpy(dtype=float)
        xga = history["away_xg"].to_numpy(dtype=float)
        y_h = np.clip(np.where(np.isnan(xgh), gh, w * xgh + (1 - w) * gh), 0.0, None)
        y_a = np.clip(np.where(np.isnan(xga), ga, w * xga + (1 - w) * ga), 0.0, None)

        age_days = (as_of - history["kickoff"]).dt.total_seconds().to_numpy() / 86400
        sample_weight = np.power(0.5, age_days / self.settings.dc_half_life_days)

        self.home_booster = lgb.LGBMRegressor(**_lgbm_params(seed=42))
        self.home_booster.fit(X, y_h, sample_weight=sample_weight, init_score=init_h)

        self.away_booster = lgb.LGBMRegressor(**_lgbm_params(seed=43))
        self.away_booster.fit(X, y_a, sample_weight=sample_weight, init_score=init_a)

        # Örneklem büyüdükçe LightGBM residual ağırlığını yumuşak artır
        ramp = (n_train - self.settings.lgbm_min_train_matches) / 120.0
        self.blend_weight = float(np.clip(ramp, 0.05, self.settings.lgbm_max_blend_weight))
        return self

    def predict_lambdas(self, home_id: int, away_id: int, features: dict[str, float]) -> tuple[float, float]:
        assert self.dc_model is not None
        dc_h, dc_a = self.dc_model.expected_goals(home_id, away_id)
        if self.home_booster is None or self.away_booster is None or self.blend_weight <= 0.0:
            return dc_h, dc_a

        X_row = pd.DataFrame([{col: features.get(col, 0.0) for col in CONTEXT_FEATURE_COLS}])
        raw_h = float(self.home_booster.predict(X_row, raw_score=True)[0])
        raw_a = float(self.away_booster.predict(X_row, raw_score=True)[0])

        # Artık düzeltmeyi aşırı sıçramalara karşı sınırla
        adj_h = float(np.clip(raw_h, -MAX_LOG_RESIDUAL, MAX_LOG_RESIDUAL))
        adj_a = float(np.clip(raw_a, -MAX_LOG_RESIDUAL, MAX_LOG_RESIDUAL))

        lam_h = float(np.exp(np.log(dc_h) + self.blend_weight * adj_h))
        lam_a = float(np.exp(np.log(dc_a) + self.blend_weight * adj_a))
        return lam_h, lam_a

    def predict_score_matrix(self, home_id: int, away_id: int, features: dict[str, float]) -> tuple[float, float, np.ndarray]:
        assert self.dc_model is not None
        lam_h, lam_a = self.predict_lambdas(home_id, away_id, features)
        matrix = score_matrix(lam_h, lam_a, self.dc_model.rho)
        if abs(self.draw_scale - 1.0) > 1e-4:
            diag = np.arange(matrix.shape[0])
            matrix[diag, diag] *= self.draw_scale
            matrix /= matrix.sum()
        return lam_h, lam_a, matrix

    def _calibrate_draw_scale(self, history: pd.DataFrame) -> float:
        """Geçmiş maçlardaki gerçekleşen beraberlik oranına göre köşegen ölçeğini hafifçe kalibre eder."""
        assert self.dc_model is not None
        if len(history) < 40:
            return 1.0
        obs_draw = float((history["home_goals"] == history["away_goals"]).mean())
        pred_draws = []
        for m in history.itertuples():
            lh, la = self.dc_model.expected_goals(int(m.home_id), int(m.away_id))
            mat = score_matrix(lh, la, self.dc_model.rho)
            pred_draws.append(float(np.trace(mat)))
        exp_draw = float(np.mean(pred_draws))
        if exp_draw <= 0.05:
            return 1.0
        # Yalnızca yumuşak bir çekme (shrinkage) uygula; aşırı kalibrasyonu önle
        ratio = (obs_draw * len(history) + 0.25 * 40) / (exp_draw * len(history) + 0.25 * 40)
        return float(np.clip(ratio, 0.90, 1.25))
