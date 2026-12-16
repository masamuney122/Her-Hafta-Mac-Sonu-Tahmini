"""Skor matrisinden pazar olasılıkları ve tahmin metrikleri."""

from dataclasses import dataclass

import numpy as np


@dataclass
class MarketProbabilities:
    home: float
    draw: float
    away: float
    over_25: float
    top3_scores: list[tuple[str, float]]


def market_probabilities(matrix: np.ndarray) -> MarketProbabilities:
    goals = np.arange(matrix.shape[0])
    total = goals[:, None] + goals[None, :]
    flat_order = np.argsort(matrix, axis=None)[::-1][:3]
    top3 = [(f"{i}-{j}", float(matrix[i, j])) for i, j in (np.unravel_index(k, matrix.shape) for k in flat_order)]
    return MarketProbabilities(
        home=float(np.tril(matrix, -1).sum()),
        draw=float(np.trace(matrix)),
        away=float(np.triu(matrix, 1).sum()),
        over_25=float(matrix[total >= 3].sum()),
        top3_scores=top3,
    )


def outcome_index(home_goals: int, away_goals: int) -> int:
    """0 = ev sahibi kazanır, 1 = beraberlik, 2 = deplasman kazanır."""
    return 0 if home_goals > away_goals else (1 if home_goals == away_goals else 2)


def ranked_probability_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Sıralı sonuçlar (1 > X > 2) için RPS. 0 = mükemmel; düşük daha iyi."""
    probs = np.atleast_2d(probs)
    observed = np.eye(3)[outcomes]
    cum_diff = np.cumsum(probs, axis=1)[:, :2] - np.cumsum(observed, axis=1)[:, :2]
    return float(np.mean(np.sum(cum_diff ** 2, axis=1) / 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.atleast_2d(probs)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(outcomes)), outcomes], 1e-12, None))))


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    probs = np.atleast_2d(probs)
    return float(np.mean(np.sum((probs - np.eye(3)[outcomes]) ** 2, axis=1)))
