"""Piyasa oranlarını olasılığa çevirir (bahis marjını temizleyerek)."""

import numpy as np
import pandas as pd


def implied_probabilities(odds: list[float]) -> list[float]:
    """1 / oran, toplamı 1 olacak şekilde normalize edilir (oransal marj temizleme)."""
    raw = 1.0 / np.asarray(odds, dtype=float)
    return (raw / raw.sum()).tolist()


def latest_market_probs(odds: pd.DataFrame, match_id: int, before: pd.Timestamp) -> list[float] | None:
    """Maç başlamadan önce alınmış en güncel 1-X-2 oranlarından olasılık."""
    rows = odds[(odds["match_id"] == match_id) & (odds["captured_at"] < before)]
    if rows.empty:
        return None
    last = rows.sort_values("captured_at").iloc[-1]
    return implied_probabilities([last["odds_home"], last["odds_draw"], last["odds_away"]])
