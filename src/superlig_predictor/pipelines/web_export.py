"""GitHub Pages statik web vitrini için JSON veri dışa aktarıcısı (`docs/data/latest.json`)."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.features.data import load_league_data
from superlig_predictor.features.engine import recent_form_results
from superlig_predictor.features.estimated_xi import EstimatedLineup, estimate_starting_xi
from superlig_predictor.modeling.predictor import MatchPrediction, next_round, predict_round, round_fixtures
from superlig_predictor.modeling.walk_forward import run_walk_forward


def _serialize_lineup(xi: EstimatedLineup) -> dict[str, Any]:
    return {
        "formation": xi.formation or "-",
        "matches_sampled": xi.matches_sampled,
        "starters": [
            {
                "name": s.player_name,
                "position": s.position,
                "play_probability": round(s.play_probability, 2),
                "status": s.status,
                "recent_starts": s.recent_starts,
                "season_minutes": s.season_minutes,
                "replaces": s.replaces_player_name,
            }
            for s in xi.starters
        ],
        "missing": [
            {
                "name": m.player_name,
                "position": m.position,
                "status": m.status,
                "confidence": round(m.confidence, 2),
                "replacement": m.replacement_name,
            }
            for m in xi.missing_starters
        ],
    }


def _serialize_match(
    pred: MatchPrediction,
    home_xi: EstimatedLineup,
    away_xi: EstimatedLineup,
    home_form: list[str],
    away_form: list[str],
) -> dict[str, Any]:
    market = None
    max_edge = 0.0
    edge_label = None
    if pred.market_probs:
        mh, md, ma = pred.market_probs
        market = {"home": round(mh, 4), "draw": round(md, 4), "away": round(ma, 4)}
        edges = [
            ("Ev", pred.probs.home - mh),
            ("Beraberlik", pred.probs.draw - md),
            ("Deplasman", pred.probs.away - ma),
        ]
        best_side, best_val = max(edges, key=lambda kv: abs(kv[1]))
        max_edge = round(best_val, 4)
        if abs(best_val) >= 0.04:
            edge_label = f"{best_side} {best_val:+.1%}"

    return {
        "match_id": pred.match_id,
        "home_team": pred.home_name,
        "away_team": pred.away_name,
        "kickoff_utc": pred.kickoff.isoformat(),
        "lambda_home": round(pred.lambda_home, 2),
        "lambda_away": round(pred.lambda_away, 2),
        "probs": {
            "home": round(pred.probs.home, 4),
            "draw": round(pred.probs.draw, 4),
            "away": round(pred.probs.away, 4),
            "over_25": round(pred.probs.over_25, 4),
            "under_25": round(1.0 - pred.probs.over_25, 4),
        },
        "market": market,
        "max_edge": max_edge,
        "edge_label": edge_label,
        "top3_scores": [{"score": s, "prob": round(pr, 4)} for s, pr in pred.probs.top3_scores],
        "score_matrix": pred.score_matrix,
        "features": pred.features,
        "form": {
            "home": home_form,
            "away": away_form,
        },
        "lineups": {
            "home": _serialize_lineup(home_xi),
            "away": _serialize_lineup(away_xi),
        },
    }


def export_web_data(
    session: Session,
    *,
    output_path: Path = Path("docs/data/latest.json"),
    round_number: int | None = None,
    mode: str = "hybrid",
    include_backtest: bool = True,
    settings: Settings | None = None,
) -> Path:
    """Web vitrini için tüm haftalık tahmin, skor matrisi, Tahmini İlk 11 ve backtest verisini dışa aktarır."""
    cfg = settings or get_settings()
    data = load_league_data(session)
    target_round = round_number or next_round(data, cfg)
    fixtures = round_fixtures(data, cfg.current_season, target_round)
    as_of = fixtures["kickoff"].min().to_pydatetime()

    predictions = predict_round(data, target_round, cfg, mode=mode)
    fixture_teams = {int(f.match_id): (int(f.home_id), int(f.away_id)) for f in fixtures.itertuples()}

    matches_payload = []
    as_of_ts = fixtures["kickoff"].min()
    for pred in predictions:
        home_id, away_id = fixture_teams[pred.match_id]
        home_xi = estimate_starting_xi(session, home_id, cutoff_utc=as_of, settings=cfg)
        away_xi = estimate_starting_xi(session, away_id, cutoff_utc=as_of, settings=cfg)
        home_form = recent_form_results(data, home_id, as_of_ts, season=cfg.current_season, window=5)
        away_form = recent_form_results(data, away_id, as_of_ts, season=cfg.current_season, window=5)
        matches_payload.append(_serialize_match(pred, home_xi, away_xi, home_form, away_form))

    backtest_payload: dict[str, Any] = {"models": [], "n_matches": 0}
    if include_backtest:
        bt = run_walk_forward(data, start_round=1, settings=cfg, mode="compare")
        if not bt.summary.empty:
            backtest_payload["n_matches"] = int(bt.summary["n"].iloc[0])
            labels = {
                "hybrid_lgbm": "Hibrit (Dixon-Coles + LightGBM)",
                "dixon_coles": "Baz Dixon-Coles (xG + Prior)",
                "market": "Piyasa Oranları (Benchmark)",
                "base": "Tarihsel 1-X-2 Tabanı",
            }
            for key, row in bt.summary.iterrows():
                backtest_payload["models"].append(
                    {
                        "key": str(key),
                        "label": labels.get(str(key), str(key)),
                        "rps": round(float(row["rps"]), 4),
                        "log_loss": round(float(row["log_loss"]), 4),
                        "brier": round(float(row["brier"]), 4),
                    }
                )

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "season": cfg.current_season,
        "round": target_round,
        "model_name": predictions[0].model_name if predictions else mode,
        "matches": matches_payload,
        "backtest": backtest_payload,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
