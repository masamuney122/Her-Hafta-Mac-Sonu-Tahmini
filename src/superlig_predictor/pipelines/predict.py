"""Tahminleri `model_runs` + `predictions` tablolarına kaydeder."""

from dataclasses import asdict

from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.db.models import ModelRun, Prediction
from superlig_predictor.modeling.predictor import MODEL_NAME, MatchPrediction, dixon_coles_config


def save_predictions(session: Session, predictions: list[MatchPrediction], round_number: int,
                     settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    model_name = predictions[0].model_name if predictions else MODEL_NAME
    run = ModelRun(model_name=model_name,
                   config_json={**asdict(dixon_coles_config(settings)), "season": settings.current_season,
                                "round": round_number})
    session.add(run)
    session.flush()
    for p in predictions:
        market = p.market_probs or [None, None, None]
        session.add(Prediction(
            match_id=p.match_id, model_run_id=run.id, lambda_home=p.lambda_home, lambda_away=p.lambda_away,
            prob_home=p.probs.home, prob_draw=p.probs.draw, prob_away=p.probs.away, prob_over_25=p.probs.over_25,
            market_prob_home=market[0], market_prob_draw=market[1], market_prob_away=market[2],
            top3_scores_json=[[score, prob] for score, prob in p.probs.top3_scores],
            score_matrix_json=p.score_matrix, feature_snapshot_json=p.features))
    session.flush()
    return run.id
