"""Fikstür bağlamı: dinlenme günü ve yoğunluk.

Avrupa ve kupa maçları da hesaba katılır. Maç tarihleri önceden ilan
edildiği için, tahmin anında henüz oynanmamış ama tahmin edilen maçtan önce
olan fikstürler de kullanılabilir (sızıntı değildir).
"""

import pandas as pd

from superlig_predictor.core.enums import MatchStatus

MAX_REST_DAYS = 14.0


def team_rest_features(matches: pd.DataFrame, team_id: int, kickoff: pd.Timestamp) -> dict[str, float]:
    played = matches[(matches["status"] != MatchStatus.POSTPONED) & (matches["kickoff"] < kickoff)
                     & ((matches["home_id"] == team_id) | (matches["away_id"] == team_id))]
    if played.empty:
        rest_days = MAX_REST_DAYS
    else:
        rest_days = min((kickoff - played["kickoff"].max()).total_seconds() / 86400, MAX_REST_DAYS)
    last_14_days = int((played["kickoff"] >= kickoff - pd.Timedelta(days=14)).sum())
    return {"rest_days": round(rest_days, 2), "matches_last_14d": last_14_days}


def match_context_features(matches: pd.DataFrame, home_id: int, away_id: int,
                           kickoff: pd.Timestamp) -> dict[str, float]:
    home = team_rest_features(matches, home_id, kickoff)
    away = team_rest_features(matches, away_id, kickoff)
    return {
        "home_rest_days": home["rest_days"],
        "away_rest_days": away["rest_days"],
        "rest_days_diff": round(home["rest_days"] - away["rest_days"], 2),
        "home_matches_last_14d": home["matches_last_14d"],
        "away_matches_last_14d": away["matches_last_14d"],
    }
