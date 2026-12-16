"""Cron / Windows Görev Zamanlayıcı uyumlu haftalık çalıştırıcı.

Kullanım (Cron / Windows Task Scheduler — her Perşembe 10:00 UTC):
    superlig run-weekly --provider espn --llm auto --mode hybrid
"""

import logging
import time
from datetime import UTC, datetime, timedelta

from superlig_predictor.db.session import create_schema, make_engine, session_scope
from superlig_predictor.pipelines.weekly import run_weekly_pipeline

log = logging.getLogger(__name__)


def seconds_until_next_run(target_weekday: int = 3, target_hour_utc: int = 10, now: datetime | None = None) -> float:
    """Bir sonraki hedef (gün, saat UTC) anına kalan saniye. 0=Pzt .. 3=Per .. 6=Paz."""
    current = now or datetime.now(UTC)
    days_ahead = (target_weekday - current.weekday()) % 7
    candidate = current.replace(hour=target_hour_utc, minute=0, second=0, microsecond=0) + timedelta(days=days_ahead)
    if candidate <= current:
        candidate += timedelta(days=7)
    return (candidate - current).total_seconds()


def run_scheduler_loop(
    *,
    weekday: int = 3,
    hour_utc: int = 10,
    provider: str = "espn",
    llm: str = "auto",
    mode: str = "hybrid",
) -> None:
    """Sürekli çalışan basit haftalık zamanlayıcı (CTRL+C ile durdurulur)."""
    engine = make_engine()
    create_schema(engine)
    while True:
        wait_s = seconds_until_next_run(weekday, hour_utc)
        log.info("Bir sonraki haftalık çalışma %.1f saat sonra.", wait_s / 3600.0)
        time.sleep(wait_s)
        with session_scope(engine) as session:
            result = run_weekly_pipeline(session, provider_name=provider, llm_mode=llm, model_mode=mode)
            log.info("Hafta %d tamamlandı (run_id=%d, bülten=%s)", result.round_number, result.model_run_id, result.report_path)
