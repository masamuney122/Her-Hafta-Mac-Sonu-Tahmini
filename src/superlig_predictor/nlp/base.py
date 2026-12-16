"""Soyut LLM arayüzü: Gemini, OpenAI veya lokal LLM kolayca değiştirilebilir."""

from abc import ABC, abstractmethod

from superlig_predictor.nlp.schemas import AvailabilityExtraction
from superlig_predictor.providers.rss_news import NewsArticle


class LLMClient(ABC):
    provider_name: str

    @abstractmethod
    def extract_availability(
        self,
        articles: list[NewsArticle],
        *,
        team_name: str,
        roster_names: list[str] | None = None,
    ) -> list[AvailabilityExtraction]:
        """Verilen haber özetlerinden yapılandırılmış oyuncu sakatlık/ceza kayıtları çıkarır."""
