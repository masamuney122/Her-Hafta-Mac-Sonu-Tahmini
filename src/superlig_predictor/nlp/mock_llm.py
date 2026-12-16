"""Offline testler ve API anahtarsız çalıştırma için deterministik kural tabanlı çıkarıcı."""

from superlig_predictor.core.text_norm import normalize_name
from superlig_predictor.nlp.base import LLMClient
from superlig_predictor.nlp.schemas import AvailabilityExtraction, StatusLiteral
from superlig_predictor.providers.rss_news import NewsArticle

_STATUS_RULES: list[tuple[StatusLiteral, tuple[str, ...], float]] = [
    ("suspended", ("cezali", "kirmizi kart", "sari kart siniri", "pfdk", "men cezasi"), 0.85),
    ("excluded", ("kadro disi", "kadroya alinmadi", "kadrodan cikarildi"), 0.80),
    ("doubtful", ("supheli", "belirsiz", "mac saatinde", "durumu net degil"), 0.65),
    ("available", ("iyilesti", "takima dondu", "idmana cikti", "oynayabilecek", "hazir"), 0.75),
    ("injured", ("sakat", "sakatlandi", "ameliyat", "yirtik", "kopma", "tedavi", "yok"), 0.80),
]


class RuleBasedLLMClient(LLMClient):
    provider_name = "mock_rules"

    def extract_availability(
        self,
        articles: list[NewsArticle],
        *,
        team_name: str,
        roster_names: list[str] | None = None,
    ) -> list[AvailabilityExtraction]:
        if not articles or not roster_names:
            return []

        norm_roster = [(name, normalize_name(name)) for name in roster_names if name]
        results: list[AvailabilityExtraction] = []
        seen: set[tuple[str, str, str]] = set()

        for art in articles:
            blob = normalize_name(f"{art.title} {art.summary}")
            detected = self._detect_status(blob)
            if detected is None:
                continue
            status, confidence = detected

            for raw_name, norm_name in norm_roster:
                surname = norm_name.split()[-1] if norm_name else ""
                if (norm_name and norm_name in blob) or (len(surname) >= 5 and surname in blob):
                    key = (art.url, raw_name, status)
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append(
                        AvailabilityExtraction(
                            player_name=raw_name,
                            team_name=team_name,
                            status=status,
                            expected_return=None,
                            confidence=confidence,
                            source_url=art.url,
                            source_summary=art.title[:220],
                        )
                    )
        return results

    @staticmethod
    def _detect_status(norm_blob: str) -> tuple[StatusLiteral, float] | None:
        for status, keywords, conf in _STATUS_RULES:
            if any(kw in norm_blob for kw in keywords):
                return status, conf
        return None
