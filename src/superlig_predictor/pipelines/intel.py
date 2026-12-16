"""Haftalık haber ve sakatlık istihbaratı akışı (RSS -> LLM -> EntityMatcher -> DB)."""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.db.models import Player, PlayerAvailability, Team
from superlig_predictor.nlp.base import LLMClient
from superlig_predictor.nlp.entity_matcher import EntityMatcher
from superlig_predictor.nlp.gemini_client import GeminiLLMClient
from superlig_predictor.nlp.mock_llm import RuleBasedLLMClient
from superlig_predictor.providers.http_client import CachedHttpClient
from superlig_predictor.providers.rss_news import RssNewsProvider

log = logging.getLogger(__name__)


@dataclass
class IntelRunSummary:
    llm_provider: str
    teams_scanned: int = 0
    articles_fetched: int = 0
    records_extracted: int = 0
    records_matched: int = 0
    records_unmatched: int = 0
    cache_hits: int = 0
    network_requests: int = 0
    unmatched_names: list[str] = field(default_factory=list)


def select_llm_client(mode: str = "auto", settings: Settings | None = None) -> LLMClient:
    cfg = settings or get_settings()
    if mode == "mock":
        return RuleBasedLLMClient()
    if mode == "gemini":
        return GeminiLLMClient(settings=cfg)
    if mode == "auto":
        if cfg.gemini_api_key:
            return GeminiLLMClient(settings=cfg)
        log.info("GEMINI_API_KEY bulunamadı; kural tabanlı çıkarıcı (mock_rules) kullanılıyor.")
        return RuleBasedLLMClient()
    raise ValueError(f"Desteklenmeyen LLM modu: {mode}")


def run_intel_sync(
    session: Session,
    *,
    team_names: list[str] | None = None,
    llm_mode: str = "auto",
    llm_client: LLMClient | None = None,
    days: int = 3,
    include_sports_feeds: bool = False,
    refresh_cache: bool = False,
    jitter_range: tuple[float, float] | None = None,
) -> IntelRunSummary:
    settings = get_settings()
    llm = llm_client or select_llm_client(llm_mode, settings=settings)
    matcher = EntityMatcher(session)

    if team_names:
        target_teams: list[Team] = []
        for raw_name in team_names:
            matched = matcher.match_team(raw_name)
            if matched is None:
                log.warning("Takım veritabanında bulunamadı: %s", raw_name)
                continue
            team = session.get(Team, matched.entity_id)
            if team is not None:
                target_teams.append(team)
    else:
        target_teams = list(session.scalars(select(Team).where(Team.country == "TR").order_by(Team.canonical_name)).all())

    summary = IntelRunSummary(llm_provider=llm.provider_name)
    now = datetime.now(UTC)

    with CachedHttpClient(session, jitter_range=jitter_range) as http:
        rss = RssNewsProvider(http, refresh_cache=refresh_cache)
        for team in target_teams:
            summary.teams_scanned += 1
            articles = rss.fetch_team_news(
                team.canonical_name,
                days=days,
                include_sports_feeds=include_sports_feeds,
            )
            summary.articles_fetched += len(articles)
            if not articles:
                continue

            roster_names = list(
                session.scalars(select(Player.canonical_name).where(Player.current_team_id == team.id)).all()
            )
            try:
                extracted = llm.extract_availability(
                    articles, team_name=team.canonical_name, roster_names=roster_names
                )
            except Exception as exc:
                log.warning("LLM çıkarımı başarısız (%s): %s", team.canonical_name, exc)
                continue

            summary.records_extracted += len(extracted)
            for item in extracted:
                player_match = matcher.match_player(item.player_name, team.id)
                if player_match is not None:
                    summary.records_matched += 1
                    player_id = player_match.entity_id
                else:
                    summary.records_unmatched += 1
                    player_id = None
                    summary.unmatched_names.append(f"{item.player_name} ({team.canonical_name})")

                existing = session.scalars(
                    select(PlayerAvailability).where(
                        PlayerAvailability.source_url == item.source_url,
                        PlayerAvailability.raw_player_name == item.player_name,
                        PlayerAvailability.status == item.status,
                    )
                ).first()
                if existing is None:
                    session.add(
                        PlayerAvailability(
                            player_id=player_id,
                            raw_player_name=item.player_name,
                            team_id=team.id,
                            status=item.status,
                            expected_return=item.expected_return,
                            confidence=item.confidence,
                            source_type=f"rss_{llm.provider_name}",
                            source_url=item.source_url[:500],
                            source_summary=item.source_summary,
                            observed_at_utc=now,
                        )
                    )
                else:
                    existing.player_id = player_id
                    existing.confidence = item.confidence
                    existing.expected_return = item.expected_return
                    existing.source_summary = item.source_summary
                    existing.observed_at_utc = now

        summary.cache_hits = http.cache_hits
        summary.network_requests = http.network_requests

    session.flush()
    return summary
