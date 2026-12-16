"""Kaydedilmiş geçmiş tahminleri gerçek maç skorlarıyla değerlendirir (RPS, Log-Loss, Brier, ECE)."""

from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.enums import MatchStatus
from superlig_predictor.db.models import Match, ModelRun, Prediction
from superlig_predictor.modeling.metrics import brier_score, log_loss, outcome_index, ranked_probability_score


@dataclass
class EvaluationReport:
    n_matches: int
    rps: float | None
    log_loss: float | None
    brier: float | None
    ece: float | None
    market_rps: float | None
    n_market_matches: int


def expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 5) -> float:
    """1-X-2 olasılıkları için ortalama kalibrasyon hatası (ECE; 0 = mükemmel)."""
    probs = np.atleast_2d(probs)
    observed = np.eye(3)[outcomes]
    p_flat = probs.ravel()
    y_flat = observed.ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(p_flat)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p_flat >= lo) & (p_flat <= hi if hi == 1.0 else p_flat < hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / total) * abs(float(p_flat[mask].mean()) - float(y_flat[mask].mean()))
    return float(ece)


def evaluate_saved_predictions(session: Session, *, model_run_id: int | None = None) -> EvaluationReport:
    """`predictions` tablosundaki bitmiş maç tahminlerini gerçek skorlarla kıyaslar.

    `model_run_id` verilmezse her maç için en güncel tahmini baz alır.
    """
    stmt = (
        select(Prediction, Match)
        .join(Match, Match.id == Prediction.match_id)
        .where(Match.status == MatchStatus.FINISHED, Match.home_goals.is_not(None), Match.away_goals.is_not(None))
        .order_by(Prediction.id.desc())
    )
    if model_run_id is not None:
        stmt = stmt.where(Prediction.model_run_id == model_run_id)

    rows = session.execute(stmt).all()
    if not rows:
        return EvaluationReport(0, None, None, None, None, None, 0)

    # Her maç için en son üretilen tahmini al
    latest_by_match: dict[int, tuple[Prediction, Match]] = {}
    for pred, match in rows:
        if match.id not in latest_by_match:
            latest_by_match[match.id] = (pred, match)

    model_probs = []
    outcomes = []
    market_probs = []
    market_outcomes = []

    for pred, match in latest_by_match.values():
        y = outcome_index(int(match.home_goals), int(match.away_goals))
        model_probs.append([pred.prob_home, pred.prob_draw, pred.prob_away])
        outcomes.append(y)
        if pred.market_prob_home is not None and pred.market_prob_draw is not None and pred.market_prob_away is not None:
            market_probs.append([pred.market_prob_home, pred.market_prob_draw, pred.market_prob_away])
            market_outcomes.append(y)

    p_arr = np.asarray(model_probs, dtype=float)
    y_arr = np.asarray(outcomes, dtype=int)
    m_rps = (
        ranked_probability_score(np.asarray(market_probs, dtype=float), np.asarray(market_outcomes, dtype=int))
        if market_probs
        else None
    )
    return EvaluationReport(
        n_matches=len(outcomes),
        rps=ranked_probability_score(p_arr, y_arr),
        log_loss=log_loss(p_arr, y_arr),
        brier=brier_score(p_arr, y_arr),
        ece=expected_calibration_error(p_arr, y_arr),
        market_rps=m_rps,
        n_market_matches=len(market_outcomes),
    )


def update_run_metrics(session: Session, model_run_id: int) -> EvaluationReport:
    report = evaluate_saved_predictions(session, model_run_id=model_run_id)
    run = session.get(ModelRun, model_run_id)
    if run is not None and report.n_matches > 0:
        run.metrics_json = {
            "n_matches": report.n_matches,
            "rps": round(report.rps, 4) if report.rps is not None else None,
            "log_loss": round(report.log_loss, 4) if report.log_loss is not None else None,
            "brier": round(report.brier, 4) if report.brier is not None else None,
            "ece": round(report.ece, 4) if report.ece is not None else None,
        }
        session.flush()
    return report
