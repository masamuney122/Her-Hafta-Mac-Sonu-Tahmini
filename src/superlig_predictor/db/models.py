"""SQLAlchemy ORM modelleri.

Tüm zaman damgaları UTC'dir. Veri sızıntısını önlemek için her olay kaydı
(maç, sakatlık, oran) ne zaman bilindiğini gösteren bir zaman damgası taşır.
"""

from datetime import date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# PostgreSQL'de JSONB / BIGINT, testlerde kullanılan SQLite'ta JSON / INTEGER.
JsonType = JSON().with_variant(JSONB(), "postgresql")
BigIntPK = BigInteger().with_variant(Integer(), "sqlite")


class Base(DeclarativeBase):
    pass


# --------------------------------------------------------------------------- referans

class Season(Base):
    __tablename__ = "seasons"
    __table_args__ = (UniqueConstraint("league_code", "code"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    league_code: Mapped[str] = mapped_column(String(16))
    code: Mapped[str] = mapped_column(String(16))           # "2026-27"
    scope: Mapped[str] = mapped_column(String(24))          # SeasonScope
    start_date: Mapped[date | None] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(80), unique=True)
    short_name: Mapped[str | None] = mapped_column(String(16))
    country: Mapped[str] = mapped_column(String(3), default="TR")
    squad_value_eur: Mapped[float | None] = mapped_column(Float)
    # Sezon başı güç bilgisi (log ölçeği; 0 = lig ortalaması). defense > 0 = daha çok gol yer.
    prior_attack: Mapped[float | None] = mapped_column(Float)
    prior_defense: Mapped[float | None] = mapped_column(Float)
    prior_source: Mapped[str | None] = mapped_column(String(64))


class TeamAlias(Base):
    __tablename__ = "team_aliases"

    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id", ondelete="CASCADE"), index=True)
    alias_raw: Mapped[str] = mapped_column(String(120))
    alias_normalized: Mapped[str] = mapped_column(String(120), unique=True)
    source: Mapped[str] = mapped_column(String(32))


class ExternalRef(Base):
    """Kaynak sistemdeki ID -> bizim ID eşlemesi (sofascore, fotmob, transfermarkt, seed...)."""

    __tablename__ = "external_refs"
    __table_args__ = (
        UniqueConstraint("source", "entity_type", "external_id"),
        Index("ix_external_refs_entity", "entity_type", "entity_id"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    source: Mapped[str] = mapped_column(String(32))
    entity_type: Mapped[str] = mapped_column(String(32))    # team / player / match
    external_id: Mapped[str] = mapped_column(String(128))
    entity_id: Mapped[int] = mapped_column(Integer)


class Player(Base):
    __tablename__ = "players"

    id: Mapped[int] = mapped_column(primary_key=True)
    current_team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.id"), index=True)
    canonical_name: Mapped[str] = mapped_column(String(120))
    normalized_name: Mapped[str] = mapped_column(String(120), index=True)
    primary_position: Mapped[str] = mapped_column(String(8))   # GK/CB/FB/DM/CM/AM/W/ST
    secondary_positions: Mapped[list | None] = mapped_column(JsonType)
    birth_date: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class PlayerAlias(Base):
    __tablename__ = "player_aliases"
    __table_args__ = (UniqueConstraint("player_id", "alias_normalized"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id", ondelete="CASCADE"))
    alias_raw: Mapped[str] = mapped_column(String(120))
    alias_normalized: Mapped[str] = mapped_column(String(120), index=True)
    source: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float, default=1.0)


# --------------------------------------------------------------------------- maçlar

class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint("season_id", "competition_code", "home_team_id", "away_team_id", "kickoff_utc"),
        Index("ix_matches_season_round", "season_id", "round_number", "status"),
        Index("ix_matches_home_kickoff", "home_team_id", "kickoff_utc"),
        Index("ix_matches_away_kickoff", "away_team_id", "kickoff_utc"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    season_id: Mapped[int] = mapped_column(ForeignKey("seasons.id"))
    # Avrupa / kupa maçları sadece dinlenme günü hesabı için tutulur.
    competition_code: Mapped[str] = mapped_column(String(8))
    round_number: Mapped[int | None] = mapped_column(SmallInteger)
    kickoff_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(16))
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    home_goals: Mapped[int | None] = mapped_column(SmallInteger)
    away_goals: Mapped[int | None] = mapped_column(SmallInteger)
    home_xg: Mapped[float | None] = mapped_column(Float)
    away_xg: Mapped[float | None] = mapped_column(Float)


class PlayerMatchStat(Base):
    __tablename__ = "player_match_stats"
    __table_args__ = (
        UniqueConstraint("match_id", "player_id"),
        Index("ix_pms_player_match", "player_id", "match_id"),
        Index("ix_pms_team_match", "team_id", "match_id", "is_starter"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"))
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"))
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    is_starter: Mapped[bool] = mapped_column(Boolean)
    minutes_played: Mapped[int] = mapped_column(SmallInteger)
    played_position: Mapped[str | None] = mapped_column(String(8))
    rating: Mapped[float | None] = mapped_column(Float)
    goals: Mapped[int] = mapped_column(SmallInteger, default=0)
    assists: Mapped[int] = mapped_column(SmallInteger, default=0)
    xg: Mapped[float | None] = mapped_column(Float)          # Süper Lig'de bazen eksik
    xa: Mapped[float | None] = mapped_column(Float)
    shots: Mapped[int | None] = mapped_column(SmallInteger)
    key_passes: Mapped[int | None] = mapped_column(SmallInteger)


class MatchFormation(Base):
    __tablename__ = "match_formations"
    __table_args__ = (UniqueConstraint("match_id", "side"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"))
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    side: Mapped[str] = mapped_column(String(4))             # home / away
    formation: Mapped[str] = mapped_column(String(16), index=True)  # "4-2-3-1"
    manager_name: Mapped[str | None] = mapped_column(String(80))


class PlayerAvailability(Base):
    __tablename__ = "player_availability"
    __table_args__ = (
        UniqueConstraint("source_url", "raw_player_name", "status"),
        Index("ix_avail_team_observed", "team_id", "observed_at_utc"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    player_id: Mapped[int | None] = mapped_column(ForeignKey("players.id"), index=True)
    raw_player_name: Mapped[str] = mapped_column(String(120))
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"))
    status: Mapped[str] = mapped_column(String(16))          # AvailabilityStatus
    expected_return: Mapped[str | None] = mapped_column(String(64))
    confidence: Mapped[float] = mapped_column(Float)
    source_type: Mapped[str] = mapped_column(String(32))
    source_url: Mapped[str] = mapped_column(String(500))
    source_summary: Mapped[str | None] = mapped_column(Text)
    observed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MatchMarketOdds(Base):
    """Maç öncesi piyasa oranları: modelimizi kıyaslamak (benchmark) için."""

    __tablename__ = "match_market_odds"
    __table_args__ = (UniqueConstraint("match_id", "bookmaker", "captured_at_utc"),)

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    bookmaker: Mapped[str] = mapped_column(String(40))
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    odds_home: Mapped[float] = mapped_column(Float)
    odds_draw: Mapped[float] = mapped_column(Float)
    odds_away: Mapped[float] = mapped_column(Float)
    odds_over_25: Mapped[float | None] = mapped_column(Float)
    odds_under_25: Mapped[float | None] = mapped_column(Float)


# --------------------------------------------------------------------------- önbellek & tahmin

class RawSourceCache(Base):
    __tablename__ = "raw_source_cache"
    __table_args__ = (
        UniqueConstraint("source", "entity_type", "external_key", "payload_hash"),
        Index("ix_raw_cache_lookup", "source", "entity_type", "external_key", "fetched_at_utc"),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    source: Mapped[str] = mapped_column(String(32))
    entity_type: Mapped[str] = mapped_column(String(32))
    external_key: Mapped[str] = mapped_column(String(200))
    request_url: Mapped[str | None] = mapped_column(String(1000))
    http_status: Mapped[int | None] = mapped_column(SmallInteger)
    payload_json: Mapped[dict | None] = mapped_column(JsonType)
    payload_text: Mapped[str | None] = mapped_column(Text)
    payload_hash: Mapped[str] = mapped_column(String(64))
    fetched_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    parsed_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64))
    config_json: Mapped[dict | None] = mapped_column(JsonType)
    metrics_json: Mapped[dict | None] = mapped_column(JsonType)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("match_id", "model_run_id"),)

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"))
    lambda_home: Mapped[float] = mapped_column(Float)
    lambda_away: Mapped[float] = mapped_column(Float)
    prob_home: Mapped[float] = mapped_column(Float)
    prob_draw: Mapped[float] = mapped_column(Float)
    prob_away: Mapped[float] = mapped_column(Float)
    prob_over_25: Mapped[float] = mapped_column(Float)
    market_prob_home: Mapped[float | None] = mapped_column(Float)
    market_prob_draw: Mapped[float | None] = mapped_column(Float)
    market_prob_away: Mapped[float | None] = mapped_column(Float)
    top3_scores_json: Mapped[list] = mapped_column(JsonType)
    score_matrix_json: Mapped[list] = mapped_column(JsonType)
    feature_snapshot_json: Mapped[dict | None] = mapped_column(JsonType)
