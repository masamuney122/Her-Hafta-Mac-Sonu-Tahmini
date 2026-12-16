"""Sağlayıcı verisini veritabanına yazar.

Idempotent'tir: aynı veriyle tekrar çalıştırmak kayıt çoğaltmaz, mevcut
kayıtları günceller. Takım / oyuncu / maç eşleşmesi `external_refs` ile yapılır.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import get_settings
from superlig_predictor.core.text_norm import normalize_name
from superlig_predictor.db.models import (
    ExternalRef,
    Match,
    MatchFormation,
    MatchMarketOdds,
    Player,
    PlayerAlias,
    PlayerAvailability,
    PlayerMatchStat,
    Season,
    Team,
    TeamAlias,
)
from superlig_predictor.providers.base import SportsDataProvider

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    counts: dict[str, int] = field(default_factory=dict)
    missing_player_xg_matches: int = 0

    def add(self, key: str, n: int) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


class Ingestor:
    def __init__(self, session: Session, provider: SportsDataProvider) -> None:
        self.session = session
        self.provider = provider
        self.source = provider.source_name
        self._ref_cache: dict[tuple[str, str], int] = {}

    def run(self) -> IngestReport:
        report = IngestReport()
        season_ids = self._ingest_seasons(report)
        self._ingest_teams(report)
        self._ingest_players(report)
        self._ingest_matches(report, season_ids)
        self._ingest_formations(report)
        self._ingest_player_stats(report)
        self._ingest_availability(report)
        self._ingest_odds(report)
        self.session.flush()
        if report.missing_player_xg_matches:
            log.warning("Oyuncu xG/xA verisi eksik maç sayısı: %d", report.missing_player_xg_matches)
        return report

    # ------------------------------------------------------------------ yardımcılar

    def _resolve(self, entity_type: str, external_id: str) -> int:
        key = (entity_type, external_id)
        if key not in self._ref_cache:
            entity_id = self.session.scalar(select(ExternalRef.entity_id).where(
                ExternalRef.source == self.source, ExternalRef.entity_type == entity_type,
                ExternalRef.external_id == external_id))
            if entity_id is None:
                raise KeyError(f"Bilinmeyen {entity_type}: {external_id}")
            self._ref_cache[key] = entity_id
        return self._ref_cache[key]

    def _upsert_by_ref(self, entity_type: str, external_id: str, model: type, values: dict[str, Any]) -> int:
        try:
            obj = self.session.get(model, self._resolve(entity_type, external_id))
            for key, value in values.items():
                setattr(obj, key, value)
        except KeyError:
            obj = model(**values)
            self.session.add(obj)
            self.session.flush()
            self.session.add(ExternalRef(source=self.source, entity_type=entity_type,
                                         external_id=external_id, entity_id=obj.id))
            self._ref_cache[(entity_type, external_id)] = obj.id
        return obj.id

    def _upsert_by_key(self, model: type, key: dict[str, Any], values: dict[str, Any]) -> None:
        obj = self.session.scalars(select(model).filter_by(**key)).first()
        if obj is None:
            self.session.add(model(**key, **values))
        else:
            for name, value in values.items():
                setattr(obj, name, value)

    # ------------------------------------------------------------------ varlıklar

    def _ingest_seasons(self, report: IngestReport) -> dict[str, int]:
        league = get_settings().league_code
        for s in self.provider.get_seasons():
            self._upsert_by_key(Season, {"league_code": league, "code": s.code},
                                {"scope": s.scope, "start_date": s.start_date, "end_date": s.end_date,
                                 "is_active": s.is_active})
        self.session.flush()
        report.add("seasons", len(self.provider.get_seasons()))
        return {s.code: s.id for s in self.session.scalars(select(Season).where(Season.league_code == league))}

    def _ingest_teams(self, report: IngestReport) -> None:
        teams = self.provider.get_teams()
        for t in teams:
            team_id = self._resolve_or_upsert_team(t)
            for alias in {t.name, t.short_name, *t.aliases}:
                norm = normalize_name(alias)
                if not norm:
                    continue
                existing = self.session.scalars(select(TeamAlias).where(TeamAlias.alias_normalized == norm)).first()
                if existing is None:
                    self.session.add(TeamAlias(team_id=team_id, alias_raw=alias, alias_normalized=norm,
                                               source=self.source))
        report.add("teams", len(teams))

    def _resolve_or_upsert_team(self, t) -> int:
        try:
            team = self.session.get(Team, self._resolve("team", t.ref))
            if t.squad_value_eur is not None:
                team.squad_value_eur = t.squad_value_eur
            return team.id
        except KeyError:
            pass

        # Başka bir kaynaktan aynı takım zaten eklenmişse alias/isim üzerinden eşle.
        norm_name = normalize_name(t.name)
        alias_row = self.session.scalars(select(TeamAlias).where(TeamAlias.alias_normalized == norm_name)).first()
        if alias_row is not None:
            team_id = alias_row.team_id
        else:
            existing_team = self.session.scalars(select(Team).where(Team.canonical_name == t.name)).first()
            if existing_team is not None:
                team_id = existing_team.id
            else:
                team = Team(canonical_name=t.name, short_name=t.short_name, country=t.country,
                            squad_value_eur=t.squad_value_eur)
                self.session.add(team)
                self.session.flush()
                team_id = team.id

        self.session.add(ExternalRef(source=self.source, entity_type="team", external_id=t.ref, entity_id=team_id))
        self._ref_cache[("team", t.ref)] = team_id
        return team_id

    def _ingest_players(self, report: IngestReport) -> None:
        players = self.provider.get_players()
        for p in players:
            player_id = self._upsert_by_ref("player", p.ref, Player, {
                "current_team_id": self._resolve("team", p.team_ref), "canonical_name": p.name,
                "normalized_name": normalize_name(p.name), "primary_position": p.position})
            for alias in {p.name, *p.aliases}:
                self._upsert_by_key(PlayerAlias, {"player_id": player_id, "alias_normalized": normalize_name(alias)},
                                    {"alias_raw": alias, "source": self.source})
        report.add("players", len(players))

    def _ingest_matches(self, report: IngestReport, season_ids: dict[str, int]) -> None:
        matches = self.provider.get_matches()
        for m in matches:
            self._upsert_by_ref("match", m.ref, Match, {
                "season_id": season_ids[m.season_code], "competition_code": m.competition,
                "round_number": m.round_number, "kickoff_utc": m.kickoff_utc, "status": m.status,
                "home_team_id": self._resolve("team", m.home_ref), "away_team_id": self._resolve("team", m.away_ref),
                "home_goals": m.home_goals, "away_goals": m.away_goals, "home_xg": m.home_xg, "away_xg": m.away_xg})
        report.add("matches", len(matches))

    def _ingest_formations(self, report: IngestReport) -> None:
        formations = self.provider.get_formations()
        for f in formations:
            self._upsert_by_key(MatchFormation, {"match_id": self._resolve("match", f.match_ref), "side": f.side},
                                {"team_id": self._resolve("team", f.team_ref), "formation": f.formation})
        report.add("formations", len(formations))

    def _ingest_player_stats(self, report: IngestReport) -> None:
        stats = self.provider.get_player_stats()
        missing_xg_matches = set()
        for s in stats:
            match_id = self._resolve("match", s.match_ref)
            if s.xg is None:
                missing_xg_matches.add(match_id)
            values = s.model_dump(exclude={"match_ref", "player_ref", "team_ref"})
            values["team_id"] = self._resolve("team", s.team_ref)
            self._upsert_by_key(PlayerMatchStat, {"match_id": match_id,
                                                  "player_id": self._resolve("player", s.player_ref)}, values)
        report.add("player_match_stats", len(stats))
        report.missing_player_xg_matches = len(missing_xg_matches)

    def _ingest_availability(self, report: IngestReport) -> None:
        records = self.provider.get_availability()
        for a in records:
            self._upsert_by_key(PlayerAvailability,
                                {"source_url": a.source_url, "raw_player_name": a.player_name, "status": a.status},
                                {"player_id": self._resolve("player", a.player_ref),
                                 "team_id": self._resolve("team", a.team_ref), "expected_return": a.expected_return,
                                 "confidence": a.confidence, "source_type": a.source_type,
                                 "source_summary": a.source_summary, "observed_at_utc": a.observed_at_utc})
        report.add("availability", len(records))

    def _ingest_odds(self, report: IngestReport) -> None:
        odds = self.provider.get_market_odds()
        for o in odds:
            values = o.model_dump(exclude={"match_ref", "bookmaker", "captured_at_utc"})
            self._upsert_by_key(MatchMarketOdds, {"match_id": self._resolve("match", o.match_ref),
                                                  "bookmaker": o.bookmaker, "captured_at_utc": o.captured_at_utc},
                                values)
        report.add("market_odds", len(odds))
