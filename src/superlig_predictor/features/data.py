"""Veritabanından modelleme ve özellik mühendisliği için pandas tabloları yükler.

Tüm zamanlar UTC `pd.Timestamp` olarak döner. Point-in-time filtreleme
(veri sızıntısını önleme) bu tablolar üzerinde `history_before` ile yapılır.
"""

from dataclasses import dataclass, field

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.enums import Competition, MatchStatus
from superlig_predictor.db.models import (
    Match,
    MatchFormation,
    MatchMarketOdds,
    Player,
    PlayerAvailability,
    PlayerMatchStat,
    Season,
    Team,
)


@dataclass
class TeamPrior:
    attack: float
    defense: float


@dataclass
class LeagueData:
    matches: pd.DataFrame          # tüm turnuvalar
    odds: pd.DataFrame
    team_names: dict[int, str]
    priors: dict[int, TeamPrior]
    formations: pd.DataFrame = field(default_factory=pd.DataFrame)
    player_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    availability: pd.DataFrame = field(default_factory=pd.DataFrame)
    players: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def league_matches(self) -> pd.DataFrame:
        return self.matches[self.matches["competition"] == Competition.SUPER_LIG]


def history_before(matches: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Sadece `cutoff` anından ÖNCE bitmiş maçlar. Sızıntı koruması burada."""
    return matches[(matches["kickoff"] < cutoff) & (matches["status"] == MatchStatus.FINISHED)]


def load_league_data(session: Session) -> LeagueData:
    rows = session.execute(
        select(
            Match.id, Season.code, Match.competition_code, Match.round_number, Match.kickoff_utc, Match.status,
            Match.home_team_id, Match.away_team_id, Match.home_goals, Match.away_goals,
            Match.home_xg, Match.away_xg,
        ).join(Season, Season.id == Match.season_id)
    ).all()
    matches = pd.DataFrame(
        rows,
        columns=[
            "match_id", "season", "competition", "round", "kickoff", "status",
            "home_id", "away_id", "home_goals", "away_goals", "home_xg", "away_xg",
        ],
    )
    matches["kickoff"] = pd.to_datetime(matches["kickoff"], utc=True)
    matches = matches.sort_values("kickoff", kind="stable").reset_index(drop=True)

    odds_rows = session.execute(
        select(
            MatchMarketOdds.match_id, MatchMarketOdds.captured_at_utc, MatchMarketOdds.odds_home,
            MatchMarketOdds.odds_draw, MatchMarketOdds.odds_away, MatchMarketOdds.odds_over_25,
            MatchMarketOdds.odds_under_25,
        )
    ).all()
    odds = pd.DataFrame(
        odds_rows,
        columns=["match_id", "captured_at", "odds_home", "odds_draw", "odds_away", "odds_over_25", "odds_under_25"],
    )
    odds["captured_at"] = pd.to_datetime(odds["captured_at"], utc=True)

    form_rows = session.execute(
        select(
            MatchFormation.match_id, MatchFormation.team_id, MatchFormation.side, MatchFormation.formation,
            Match.kickoff_utc, Season.code,
        )
        .join(Match, Match.id == MatchFormation.match_id)
        .join(Season, Season.id == Match.season_id)
    ).all()
    formations = pd.DataFrame(form_rows, columns=["match_id", "team_id", "side", "formation", "kickoff", "season"])
    formations["kickoff"] = pd.to_datetime(formations["kickoff"], utc=True)

    pms_rows = session.execute(
        select(
            PlayerMatchStat.match_id, PlayerMatchStat.player_id, PlayerMatchStat.team_id,
            PlayerMatchStat.is_starter, PlayerMatchStat.minutes_played, PlayerMatchStat.played_position,
            PlayerMatchStat.rating, PlayerMatchStat.goals, PlayerMatchStat.assists,
            PlayerMatchStat.xg, PlayerMatchStat.xa, PlayerMatchStat.shots, PlayerMatchStat.key_passes,
            Match.kickoff_utc, Season.code,
        )
        .join(Match, Match.id == PlayerMatchStat.match_id)
        .join(Season, Season.id == Match.season_id)
    ).all()
    player_stats = pd.DataFrame(
        pms_rows,
        columns=[
            "match_id", "player_id", "team_id", "is_starter", "minutes_played", "played_position",
            "rating", "goals", "assists", "xg", "xa", "shots", "key_passes", "kickoff", "season",
        ],
    )
    player_stats["kickoff"] = pd.to_datetime(player_stats["kickoff"], utc=True)

    avail_rows = session.execute(
        select(
            PlayerAvailability.player_id, PlayerAvailability.team_id, PlayerAvailability.status,
            PlayerAvailability.confidence, PlayerAvailability.observed_at_utc,
        ).where(PlayerAvailability.player_id.is_not(None))
    ).all()
    availability = pd.DataFrame(avail_rows, columns=["player_id", "team_id", "status", "confidence", "observed_at"])
    availability["observed_at"] = pd.to_datetime(availability["observed_at"], utc=True)

    player_rows = session.execute(select(Player.id, Player.current_team_id, Player.primary_position)).all()
    players = pd.DataFrame(player_rows, columns=["player_id", "team_id", "primary_position"])

    teams = session.scalars(select(Team)).all()
    priors = {
        t.id: TeamPrior(t.prior_attack, t.prior_defense)
        for t in teams
        if t.prior_attack is not None and t.prior_defense is not None
    }
    return LeagueData(
        matches=matches,
        odds=odds,
        team_names={t.id: t.canonical_name for t in teams},
        priors=priors,
        formations=formations,
        player_stats=player_stats,
        availability=availability,
        players=players,
    )
