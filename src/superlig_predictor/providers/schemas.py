"""Tüm veri sağlayıcılarının döndürdüğü ortak veri nesneleri (DTO).

`ref` alanları kaynağın kendi ID'sidir; veritabanı ID'lerine `external_refs`
tablosu üzerinden eşlenir.
"""

from datetime import date, datetime

from pydantic import BaseModel


class SeasonDTO(BaseModel):
    code: str
    scope: str
    start_date: date
    end_date: date
    is_active: bool


class TeamDTO(BaseModel):
    ref: str
    name: str
    short_name: str
    country: str = "TR"
    squad_value_eur: float | None = None
    aliases: list[str] = []


class PlayerDTO(BaseModel):
    ref: str
    team_ref: str
    name: str
    position: str
    aliases: list[str] = []


class MatchDTO(BaseModel):
    ref: str
    season_code: str
    competition: str
    round_number: int | None
    kickoff_utc: datetime
    status: str
    home_ref: str
    away_ref: str
    home_goals: int | None = None
    away_goals: int | None = None
    home_xg: float | None = None
    away_xg: float | None = None


class FormationDTO(BaseModel):
    match_ref: str
    team_ref: str
    side: str
    formation: str


class PlayerStatDTO(BaseModel):
    match_ref: str
    player_ref: str
    team_ref: str
    is_starter: bool
    minutes_played: int
    played_position: str
    rating: float | None
    goals: int
    assists: int
    xg: float | None
    xa: float | None
    shots: int | None
    key_passes: int | None


class AvailabilityDTO(BaseModel):
    player_ref: str
    team_ref: str
    player_name: str
    status: str
    expected_return: str | None
    confidence: float
    source_type: str
    source_url: str
    source_summary: str
    observed_at_utc: datetime


class OddsDTO(BaseModel):
    match_ref: str
    bookmaker: str
    captured_at_utc: datetime
    odds_home: float
    odds_draw: float
    odds_away: float
    odds_over_25: float | None = None
    odds_under_25: float | None = None
