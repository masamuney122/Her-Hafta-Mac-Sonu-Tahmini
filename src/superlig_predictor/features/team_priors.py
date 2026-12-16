"""Sezon başı takım gücü (prior) hesaplama.

prior = carryover * geçen_sezon_gücü + value_weight * log(kadro_değeri / medyan)

- Geçen sezon gücü, 2025-26 maçlarına (xG + gol) Dixon-Coles uydurularak bulunur.
- Yeni yükselen takımlara, geçen sezon ligin son 3 takımının ortalaması verilir.
- `carryover < 1`: yaz transferleri nedeniyle takımlar lig ortalamasına doğru çekilir.
- Kadro değeri (Transfermarkt, ücretsiz) yeni sezon kadro kalitesini yansıtır.
"""

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.db.models import Team
from superlig_predictor.features.data import TeamPrior, load_league_data
from superlig_predictor.modeling.dixon_coles import DixonColesConfig, DixonColesModel

PROMOTED_REFERENCE_COUNT = 3
VALUE_SIGN = {"attack": 1.0, "defense": -1.0}   # daha değerli kadro: daha çok gol atar, daha az yer


def season_end_ratings(previous_season_matches: pd.DataFrame) -> dict[int, TeamPrior]:
    """Geçen sezonun tamamına (zaman ağırlığı zayıf) Dixon-Coles uydurur ve gücü merkezler."""
    as_of = previous_season_matches["kickoff"].max() + pd.Timedelta(days=1)
    config = DixonColesConfig(half_life_days=365, prior_sd=1.0)
    team_ids = sorted(set(previous_season_matches["home_id"]) | set(previous_season_matches["away_id"]))
    model = DixonColesModel(config=config).fit(previous_season_matches, as_of, team_ids)
    mean_att = np.mean(list(model.attack.values()))
    mean_def = np.mean(list(model.defense.values()))
    return {t: TeamPrior(model.attack[t] - mean_att, model.defense[t] - mean_def) for t in team_ids}


def compute_priors(ratings: dict[int, TeamPrior], current_team_ids: list[int],
                   squad_values: dict[int, float | None], settings: Settings) -> dict[int, TeamPrior]:
    weakest = sorted(ratings.values(), key=lambda r: r.attack - r.defense)[:PROMOTED_REFERENCE_COUNT]
    promoted = TeamPrior(float(np.mean([r.attack for r in weakest])), float(np.mean([r.defense for r in weakest])))

    values = {t: squad_values.get(t) for t in current_team_ids}
    use_values = all(v for v in values.values())
    median_value = float(np.median(list(values.values()))) if use_values else 1.0

    priors = {}
    for team_id in current_team_ids:
        base = ratings.get(team_id, promoted)
        value_term = np.log(values[team_id] / median_value) if use_values else 0.0
        priors[team_id] = TeamPrior(
            attack=settings.prior_carryover * base.attack + settings.prior_value_weight * VALUE_SIGN["attack"] * value_term,
            defense=settings.prior_carryover * base.defense + settings.prior_value_weight * VALUE_SIGN["defense"] * value_term,
        )
    return priors


def update_team_priors(session: Session, settings: Settings | None = None) -> dict[int, TeamPrior]:
    """Geçen sezondan prior hesaplar ve `teams` tablosuna yazar."""
    settings = settings or get_settings()
    data = load_league_data(session)
    league = data.league_matches
    previous = league[(league["season"] == settings.previous_season) & (league["status"] == "finished")]
    current = league[league["season"] == settings.current_season]
    if previous.empty:
        raise ValueError(f"{settings.previous_season} sezonu için maç verisi yok.")

    current_ids = sorted(set(current["home_id"]) | set(current["away_id"]))
    teams = {t.id: t for t in session.scalars(select(Team).where(Team.id.in_(current_ids)))}
    priors = compute_priors(season_end_ratings(previous), current_ids,
                            {t: teams[t].squad_value_eur for t in current_ids}, settings)
    for team_id, prior in priors.items():
        teams[team_id].prior_attack = round(prior.attack, 4)
        teams[team_id].prior_defense = round(prior.defense, 4)
        teams[team_id].prior_source = f"{settings.previous_season} DC + kadro değeri"
    session.flush()
    return priors
