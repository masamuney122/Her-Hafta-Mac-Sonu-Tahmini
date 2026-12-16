"""Walk-forward doğrulama & ablation: her hafta yalnızca öncesindeki veriyle eğit, o haftayı tahmin et.

Modeller (`dixon_coles` ve `hybrid_lgbm`), piyasa oranları ve basit taban çizgisi
(geçmiş 1-X-2 frekansları) aynı maçlar üzerinde RPS / Log-Loss / Brier ile kıyaslanır.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.features.data import LeagueData, history_before
from superlig_predictor.features.engine import MatchFeatureBuilder
from superlig_predictor.modeling.metrics import brier_score, log_loss, outcome_index, ranked_probability_score
from superlig_predictor.modeling.predictor import predict_round

DEFAULT_BASE_RATES = np.array([0.45, 0.27, 0.28])


@dataclass
class BacktestResult:
    rows: pd.DataFrame                    # maç bazlı tahminler ve sonuçlar
    summary: pd.DataFrame                 # model / piyasa / taban çizgisi metrikleri

    @property
    def model_vs_market_rps(self) -> float:
        key = "hybrid_lgbm" if "hybrid_lgbm" in self.summary.index else "model"
        return float(self.summary.loc[key, "rps"] - self.summary.loc["market", "rps"])


def _base_rates(league: pd.DataFrame, as_of: pd.Timestamp) -> np.ndarray:
    past = history_before(league, as_of)
    if len(past) < 50:
        return DEFAULT_BASE_RATES
    outcomes = [outcome_index(h, a) for h, a in zip(past["home_goals"], past["away_goals"])]
    return np.bincount(outcomes, minlength=3) / len(outcomes)


def run_walk_forward(
    data: LeagueData,
    start_round: int = 1,
    end_round: int | None = None,
    settings: Settings | None = None,
    *,
    mode: str = "hybrid",
) -> BacktestResult:
    """`mode`: 'dixon_coles' | 'hybrid' | 'compare' (ikisini birden kıyaslar)."""
    settings = settings or get_settings()
    league = data.league_matches
    season = league[league["season"] == settings.current_season]
    finished_rounds = sorted(season.loc[season["status"] == "finished", "round"].unique())
    end_round = end_round or (int(max(finished_rounds)) if finished_rounds else 0)

    builder = MatchFeatureBuilder(data, settings) if mode in ("hybrid", "compare") else None
    records = []

    for round_number in range(start_round, end_round + 1):
        fixtures = season[season["round"] == round_number].set_index("match_id")
        base = _base_rates(league, fixtures["kickoff"].min())

        if mode == "compare":
            dc_preds = {p.match_id: p for p in predict_round(data, round_number, settings, mode="dixon_coles")}
            hyb_preds = predict_round(data, round_number, settings, mode="hybrid", feature_builder=builder)
            primary_preds = hyb_preds
        else:
            dc_preds = {}
            primary_preds = predict_round(data, round_number, settings, mode=mode, feature_builder=builder)

        for pred in primary_preds:
            result = fixtures.loc[pred.match_id]
            if result["status"] != "finished":
                continue
            row = {
                "round": round_number,
                "match_id": pred.match_id,
                "match": f"{pred.home_name} - {pred.away_name}",
                "score": f"{int(result['home_goals'])}-{int(result['away_goals'])}",
                "outcome": outcome_index(result["home_goals"], result["away_goals"]),
                "market": np.array(pred.market_probs) if pred.market_probs else None,
                "base": base,
            }
            if mode == "compare":
                row["dixon_coles"] = dc_preds[pred.match_id].probs_1x2
                row["hybrid_lgbm"] = pred.probs_1x2
            else:
                row["model"] = pred.probs_1x2
            records.append(row)

    rows = pd.DataFrame(records)
    model_cols = ("dixon_coles", "hybrid_lgbm") if mode == "compare" else ("model",)
    return BacktestResult(rows=rows, summary=_summarize(rows, model_cols=model_cols))


def _summarize(rows: pd.DataFrame, *, model_cols: tuple[str, ...]) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=["n", "rps", "log_loss", "brier"])
    # Adil kıyas: piyasa oranı olan maçlarla sınırla (yoksa tüm maçlar).
    eval_rows = rows[rows["market"].notna()] if rows["market"].notna().any() else rows
    outcomes = eval_rows["outcome"].to_numpy(dtype=int)
    cols = [*model_cols, *(["market"] if eval_rows["market"].notna().all() else []), "base"]
    summary = {}
    for name in cols:
        probs = np.vstack(eval_rows[name].to_numpy())
        summary[name] = {
            "n": len(eval_rows),
            "rps": ranked_probability_score(probs, outcomes),
            "log_loss": log_loss(probs, outcomes),
            "brier": brier_score(probs, outcomes),
        }
    return pd.DataFrame(summary).T
