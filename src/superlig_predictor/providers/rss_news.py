"""Google News RSS ve Türkçe spor RSS beslemelerinden sakatlık/ceza haberleri toplar.

Tüm RSS yanıtları `CachedHttpClient.get_text` ile `raw_source_cache` tablosuna
yazılır; kısa süre içindeki tekrar çalıştırmalarda harici HTTP isteği atılmaz.
"""

import html
import logging
import re
from calendar import timegm
from datetime import UTC, datetime
from urllib.parse import quote_plus

import feedparser
from pydantic import BaseModel

from superlig_predictor.core.text_norm import normalize_name
from superlig_predictor.providers.http_client import CachedHttpClient

log = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")

# Opsiyonel genel Türkçe spor RSS beslemeleri (erişilemezse uyarı verip devam eder)
TURKISH_SPORTS_RSS_FEEDS: list[tuple[str, str]] = [
    ("trt_spor", "https://www.trtspor.com.tr/sondakika.rss"),
    ("ntv_spor", "https://www.ntvspor.net/rss"),
]


class NewsArticle(BaseModel):
    title: str
    summary: str
    url: str
    published_utc: datetime
    source: str
    team_hint: str | None = None


def _clean_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = _TAG_RE.sub(" ", html.unescape(raw))
    return re.sub(r"\s+", " ", text).strip()


def _parse_entry_date(entry) -> datetime:
    parsed = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if parsed is not None:
        return datetime.fromtimestamp(timegm(parsed), tz=UTC)
    return datetime.now(UTC)


def build_google_news_rss_url(team_name: str, days: int = 3) -> str:
    query = f"{team_name} sakat cezalı when:{days}d"
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=tr&gl=TR&ceid=TR:tr"


def parse_rss_xml(xml_text: str, *, source: str, team_hint: str | None = None, limit: int = 12) -> list[NewsArticle]:
    """RSS XML metnini `NewsArticle` listesine dönüştürür (test edilebilir saf fonksiyon)."""
    feed = feedparser.parse(xml_text)
    articles: list[NewsArticle] = []
    seen_urls: set[str] = set()
    for entry in feed.entries[:limit]:
        url = str(getattr(entry, "link", "") or "").strip()
        title = _clean_html(getattr(entry, "title", ""))
        if not title or not url or url in seen_urls:
            continue
        seen_urls.add(url)
        summary = _clean_html(getattr(entry, "summary", "") or getattr(entry, "description", ""))
        articles.append(
            NewsArticle(
                title=title,
                summary=summary[:500],
                url=url,
                published_utc=_parse_entry_date(entry),
                source=source,
                team_hint=team_hint,
            )
        )
    return articles


class RssNewsProvider:
    def __init__(self, http: CachedHttpClient, *, ttl_hours: float = 2.0, refresh_cache: bool = False) -> None:
        self.http = http
        self.ttl_hours = ttl_hours
        self.refresh_cache = refresh_cache

    def fetch_team_news(
        self,
        team_name: str,
        *,
        days: int = 3,
        limit: int = 10,
        include_sports_feeds: bool = False,
    ) -> list[NewsArticle]:
        articles: list[NewsArticle] = []
        url = build_google_news_rss_url(team_name, days=days)
        key = f"gnews:{normalize_name(team_name)}:{days}d"
        try:
            xml_text = self.http.get_text(
                "google_rss",
                "rss_feed",
                key,
                url,
                refresh=self.refresh_cache,
                ttl_hours=self.ttl_hours,
                headers={"Accept": "application/rss+xml, application/xml, text/xml, */*"},
            )
            articles.extend(parse_rss_xml(xml_text, source="google_rss", team_hint=team_name, limit=limit))
            self.http.mark_parsed("google_rss", "rss_feed", key)
        except Exception as exc:
            log.warning("Google News RSS alınamadı (%s): %s", team_name, exc)

        if include_sports_feeds:
            team_norm = normalize_name(team_name)
            for feed_name, feed_url in TURKISH_SPORTS_RSS_FEEDS:
                try:
                    xml_text = self.http.get_text(
                        "tr_rss",
                        "rss_feed",
                        feed_name,
                        feed_url,
                        refresh=self.refresh_cache,
                        ttl_hours=self.ttl_hours,
                        headers={"Accept": "application/rss+xml, application/xml, text/xml, */*"},
                    )
                    for art in parse_rss_xml(xml_text, source=feed_name, team_hint=team_name, limit=30):
                        blob = normalize_name(f"{art.title} {art.summary}")
                        if team_norm in blob:
                            articles.append(art)
                except Exception as exc:
                    log.debug("Türkçe spor RSS atlandı (%s): %s", feed_name, exc)

        # URL bazlı tekilleştirme
        deduped: list[NewsArticle] = []
        seen: set[str] = set()
        for art in articles:
            if art.url not in seen:
                seen.add(art.url)
                deduped.append(art)
        return deduped[:limit]
