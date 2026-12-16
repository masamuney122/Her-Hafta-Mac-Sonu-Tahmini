import numpy as np
import pandas as pd
import pytest

from superlig_predictor.core.text_norm import normalize_name
from superlig_predictor.modeling.dixon_coles import DixonColesModel, score_matrix
from superlig_predictor.modeling.market import implied_probabilities
from superlig_predictor.modeling.metrics import log_loss, market_probabilities, ranked_probability_score


@pytest.mark.parametrize("raw, expected", [
    ("İrfan Can Kahveci", "irfan can kahveci"),
    ("IŞIK", "isik"),
    ("Çağlar Söyüncü", "caglar soyuncu"),
    ("  Abdülkerim  Bardakcı ", "abdulkerim bardakci"),
])
def test_turkish_normalization(raw, expected):
    assert normalize_name(raw) == expected


def test_score_matrix_is_valid_distribution():
    matrix = score_matrix(1.6, 1.1, rho=-0.08)
    assert matrix.sum() == pytest.approx(1.0)
    assert (matrix >= 0).all()
    probs = market_probabilities(matrix)
    assert probs.home + probs.draw + probs.away == pytest.approx(1.0)
    assert probs.home > probs.away
    assert len(probs.top3_scores) == 3


def test_rps_known_values():
    outcomes = np.array([0])
    assert ranked_probability_score(np.array([[1.0, 0, 0]]), outcomes) == pytest.approx(0.0)
    assert ranked_probability_score(np.array([[1 / 3] * 3]), outcomes) == pytest.approx(5 / 18)
    # Ev sahibi kazandığında "deplasman" demek, "beraberlik" demekten daha kötü cezalandırılmalı
    assert ranked_probability_score(np.array([[0, 0, 1.0]]), outcomes) > \
        ranked_probability_score(np.array([[0, 1.0, 0]]), outcomes)
    assert log_loss(np.array([[0.5, 0.3, 0.2]]), outcomes) == pytest.approx(-np.log(0.5))


def test_implied_probabilities_remove_margin():
    probs = implied_probabilities([1.80, 3.60, 4.50])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2]


def test_dixon_coles_recovers_stronger_team():
    rng = np.random.default_rng(0)
    rows = []
    start = pd.Timestamp("2026-08-01", tz="UTC")
    for k in range(120):
        home, away = (1, 2) if k % 2 == 0 else (2, 1)
        lam_h = 2.2 if home == 1 else 0.9
        lam_a = 0.7 if home == 1 else 1.8
        rows.append({"home_id": home, "away_id": away, "kickoff": start + pd.Timedelta(days=k),
                     "home_goals": rng.poisson(lam_h), "away_goals": rng.poisson(lam_a),
                     "home_xg": np.nan, "away_xg": np.nan})
    matches = pd.DataFrame(rows)
    model = DixonColesModel().fit(matches, start + pd.Timedelta(days=121), [1, 2])
    assert model.attack[1] > model.attack[2]
    assert model.defense[1] < model.defense[2]
