"""Canlı spor verisi ETL akışı (önbellekli HTTP + sağlayıcı fallback + idempotent kayıt)."""

import logging
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from superlig_predictor.core.enums import SeasonScope
from superlig_predictor.db.models import RawSourceCache
from superlig_predictor.pipelines.ingest import Ingestor, IngestReport
from superlig_predictor.providers.espn import ESPNProvider
from superlig_predictor.providers.http_client import CachedHttpClient, ProviderBlockedError
from superlig_predictor.providers.sofascore import SofaScoreProvider

log = logging.getLogger(__name__)


@dataclass
class EtlRunSummary:
    provider_used: str
    season_code: str
    scope: str
    ingest: IngestReport
    cache_hits: int
    network_requests: int


def run_etl_sync(
    session: Session,
    *,
    provider_name: str = "espn",
    season_code: str = "2026-27",
    scope: str = SeasonScope.FULL,
    max_matchdays: int | None = None,
    include_europe: bool = False,
    refresh_cache: bool = False,
    jitter_range: tuple[float, float] | None = None,
) -> EtlRunSummary:
    """Seçilen sağlayıcıdan ham veriyi önbelleğe alır ve veritabanına işler.

    `provider_name="auto"` veya `"sofascore"` seçildiğinde SofaScore 403/429
    verirse otomatik olarak ESPN adaptörüne geçer.
    """
    with CachedHttpClient(session, jitter_range=jitter_range) as http:
        used = provider_name
        if provider_name in ("sofascore", "auto"):
            try:
                ss = SofaScoreProvider(
                    http,
                    season_code=season_code,
                    scope=scope,
                    max_rounds=max_matchdays,
                    refresh_cache=refresh_cache,
                )
                report = Ingestor(session, ss).run()
                return EtlRunSummary(
                    provider_used="sofascore",
                    season_code=season_code,
                    scope=scope,
                    ingest=report,
                    cache_hits=http.cache_hits,
                    network_requests=http.network_requests,
                )
            except ProviderBlockedError as exc:
                if provider_name == "sofascore":
                    log.warning("SofaScore erişimi reddetti (%s). ESPN yedek sağlayıcısına geçiliyor...", exc)
                else:
                    log.info("SofaScore erişilemedi, ESPN sağlayıcısına geçiliyor.")
                used = "espn"

        if used != "espn":
            raise ValueError(f"Desteklenmeyen sağlayıcı: {provider_name}")

        espn = ESPNProvider(
            http,
            season_code=season_code,
            scope=scope,
            max_matchdays=max_matchdays,
            include_europe=include_europe,
            refresh_cache=refresh_cache,
        )
        report = Ingestor(session, espn).run()
        return EtlRunSummary(
            provider_used="espn",
            season_code=season_code,
            scope=scope,
            ingest=report,
            cache_hits=http.cache_hits,
            network_requests=http.network_requests,
        )


def cache_summary(session: Session) -> list[tuple[str, str, int]]:
    """`raw_source_cache` tablosundaki kayıt sayılarını (source, entity_type) bazında döner."""
    rows = session.execute(
        select(RawSourceCache.source, RawSourceCache.entity_type, func.count(RawSourceCache.id))
        .group_by(RawSourceCache.source, RawSourceCache.entity_type)
        .order_by(RawSourceCache.source, RawSourceCache.entity_type)
    ).all()
    return [(str(s), str(e), int(c)) for s, e, c in rows]
