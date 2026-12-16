"""Ham önbellekli (raw_source_cache) ve jitter destekli HTTP istemcisi.

Çalışma mantığı:
1. İstenen (source, entity_type, external_key) kaydı `raw_source_cache` tablosunda
   varsa ve `refresh=False` ise dışarıya hiç HTTP isteği atmadan doğrudan önbellekten döner.
2. Önbellekte yoksa (veya süresi dolmuşsa) rate-limit koruması için istekler arası
   rastgele bekleme (jitter: varsayılan 2-5 sn) uygular, geçici ağ/5xx hatalarında
   üstel geri çekilme (exponential backoff) ile tekrar dener.
3. Yanıtı SHA-256 özetiyle `raw_source_cache` tablosuna yazar; aynı içerik tekrar
   gelirse kopya satır oluşturmaz (idempotent).
"""

import hashlib
import json
import logging
import random
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.db.models import RawSourceCache

log = logging.getLogger(__name__)


class ProviderBlockedError(RuntimeError):
    """Kaynak 403/429 veya anti-bot yanıtı döndüğünde fırlatılır."""


class CachedHttpClient:
    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        jitter_range: tuple[float, float] | None = None,
    ) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.jitter_range = jitter_range or (
            self.settings.http_jitter_min_seconds,
            self.settings.http_jitter_max_seconds,
        )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=self.settings.http_timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": self.settings.http_user_agent,
                "Accept": "application/json, text/plain, */*",
            },
        )
        self._last_request_monotonic: float | None = None
        self.cache_hits = 0
        self.network_requests = 0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "CachedHttpClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ genel API

    def get_json(
        self,
        source: str,
        entity_type: str,
        external_key: str,
        url: str,
        *,
        refresh: bool = False,
        ttl_hours: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        cached = self._find_cached(source, entity_type, external_key, ttl_hours)
        if cached is not None and not refresh and cached.payload_json is not None:
            self.cache_hits += 1
            return cached.payload_json

        response = self._request_with_retry(url, headers=headers)
        payload = response.json()
        self._save_cache(
            source=source,
            entity_type=entity_type,
            external_key=external_key,
            url=url,
            http_status=response.status_code,
            payload_json=payload,
            payload_text=None,
        )
        return payload

    def get_text(
        self,
        source: str,
        entity_type: str,
        external_key: str,
        url: str,
        *,
        refresh: bool = False,
        ttl_hours: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> str:
        cached = self._find_cached(source, entity_type, external_key, ttl_hours)
        if cached is not None and not refresh and cached.payload_text is not None:
            self.cache_hits += 1
            return cached.payload_text

        response = self._request_with_retry(url, headers=headers)
        text = response.text
        self._save_cache(
            source=source,
            entity_type=entity_type,
            external_key=external_key,
            url=url,
            http_status=response.status_code,
            payload_json=None,
            payload_text=text,
        )
        return text

    def mark_parsed(self, source: str, entity_type: str, external_key: str) -> None:
        row = self._find_cached(source, entity_type, external_key, ttl_hours=None)
        if row is not None:
            row.parsed_at_utc = datetime.now(UTC)

    # ------------------------------------------------------------------ iç yardımcılar

    def _find_cached(
        self,
        source: str,
        entity_type: str,
        external_key: str,
        ttl_hours: float | None,
    ) -> RawSourceCache | None:
        row = self.session.scalars(
            select(RawSourceCache)
            .where(
                RawSourceCache.source == source,
                RawSourceCache.entity_type == entity_type,
                RawSourceCache.external_key == external_key,
            )
            .order_by(desc(RawSourceCache.fetched_at_utc))
            .limit(1)
        ).first()
        if row is None:
            return None
        if ttl_hours is not None and row.fetched_at_utc is not None:
            fetched = row.fetched_at_utc
            if fetched.tzinfo is None:
                fetched = fetched.replace(tzinfo=UTC)
            if datetime.now(UTC) - fetched > timedelta(hours=ttl_hours):
                return None
        return row

    def _request_with_retry(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.settings.http_max_retries):
            self._apply_jitter()
            try:
                self.network_requests += 1
                response = self._client.get(url, headers=headers)
            except httpx.HTTPError as exc:
                last_error = exc
                backoff = min(2 ** attempt, 8)
                log.warning("HTTP ağ hatası (%s), %ds sonra tekrar denenecek: %s", url, backoff, exc)
                time.sleep(backoff)
                continue

            if response.status_code in (403, 429):
                raise ProviderBlockedError(
                    f"Kaynak erişimi reddetti (HTTP {response.status_code}): {url}"
                )
            if response.status_code >= 500:
                last_error = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}", request=response.request, response=response
                )
                backoff = min(2 ** attempt, 8)
                log.warning("Sunucu hatası HTTP %d (%s), %ds bekleniyor", response.status_code, url, backoff)
                time.sleep(backoff)
                continue

            response.raise_for_status()
            return response

        raise RuntimeError(f"HTTP isteği başarısız ({url}): {last_error}")

    def _apply_jitter(self) -> None:
        low, high = self.jitter_range
        if self._last_request_monotonic is not None and high > 0:
            delay = random.uniform(low, high)
            elapsed = time.monotonic() - self._last_request_monotonic
            if delay > elapsed:
                time.sleep(delay - elapsed)
        self._last_request_monotonic = time.monotonic()

    def _save_cache(
        self,
        *,
        source: str,
        entity_type: str,
        external_key: str,
        url: str,
        http_status: int,
        payload_json: dict[str, Any] | None,
        payload_text: str | None,
    ) -> RawSourceCache:
        raw_bytes = (
            json.dumps(payload_json, sort_keys=True, ensure_ascii=False).encode("utf-8")
            if payload_json is not None
            else (payload_text or "").encode("utf-8")
        )
        payload_hash = hashlib.sha256(raw_bytes).hexdigest()

        existing = self.session.scalars(
            select(RawSourceCache).where(
                RawSourceCache.source == source,
                RawSourceCache.entity_type == entity_type,
                RawSourceCache.external_key == external_key,
                RawSourceCache.payload_hash == payload_hash,
            )
        ).first()
        now = datetime.now(UTC)
        if existing is not None:
            existing.fetched_at_utc = now
            return existing

        entry = RawSourceCache(
            source=source,
            entity_type=entity_type,
            external_key=external_key,
            request_url=url,
            http_status=http_status,
            payload_json=payload_json,
            payload_text=payload_text,
            payload_hash=payload_hash,
            fetched_at_utc=now,
        )
        self.session.add(entry)
        self.session.flush()
        return entry
