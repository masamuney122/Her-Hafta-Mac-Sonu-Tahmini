"""Gemini API Structured Output (JSON Schema) istemcisi.

Resmi Gemini REST API (`generativelanguage.googleapis.com`) üzerinden
`responseMimeType: "application/json"` ve katı `responseSchema` ile
yalnızca geçerli `AvailabilityExtraction` kayıtları üretir.
"""

import json
import logging
from typing import Any

import httpx

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.nlp.base import LLMClient
from superlig_predictor.nlp.schemas import AvailabilityBatch, AvailabilityExtraction
from superlig_predictor.providers.rss_news import NewsArticle

log = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Gemini Structured Output JSON Schema
_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "player_name": {"type": "STRING"},
                    "team_name": {"type": "STRING"},
                    "status": {
                        "type": "STRING",
                        "enum": ["injured", "suspended", "doubtful", "excluded", "available"],
                    },
                    "expected_return": {"type": "STRING", "nullable": True},
                    "confidence": {"type": "NUMBER"},
                    "source_url": {"type": "STRING"},
                    "source_summary": {"type": "STRING"},
                },
                "required": [
                    "player_name",
                    "team_name",
                    "status",
                    "confidence",
                    "source_url",
                    "source_summary",
                ],
            },
        }
    },
    "required": ["items"],
}

_SYSTEM_INSTRUCTION = (
    "Sen Türkiye Süper Lig maç öncesi sakatlık ve ceza istihbaratı çıkaran bir veri analistisin. "
    "Yalnızca verilen haber başlık/özetlerinde açıkça adı geçen futbolcular için kayıt üret; "
    "tahmin yürütme veya metinde geçmeyen oyuncu uydurma. "
    "Durumlar: injured (sakat), suspended (kart/disiplin cezalı), doubtful (şüpheli/belirsiz), "
    "excluded (kadro dışı/teknik karar), available (iyileşti/döndü/oynayabilecek). "
    "Türk spor basınındaki clickbait başlıklara karşı temkinli ol: kesin bilgi yoksa confidence <= 0.6 ver."
)


class GeminiLLMClient(LLMClient):
    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.api_key = api_key or cfg.gemini_api_key
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY tanımlı değil (.env dosyasına ekleyin).")
        self.model = model or cfg.gemini_model
        self._client = client

    def extract_availability(
        self,
        articles: list[NewsArticle],
        *,
        team_name: str,
        roster_names: list[str] | None = None,
    ) -> list[AvailabilityExtraction]:
        if not articles:
            return []

        prompt = self._build_prompt(articles, team_name=team_name, roster_names=roster_names)
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": _RESPONSE_SCHEMA,
            },
        }

        headers = {"x-goog-api-key": self.api_key}
        if self._client is not None:
            response = self._client.post(url, headers=headers, json=body, timeout=40.0)
        else:
            with httpx.Client(timeout=40.0) as http:
                response = http.post(url, headers=headers, json=body)

        response.raise_for_status()
        data = response.json()
        text = self._extract_text(data)
        if not text:
            return []

        parsed = AvailabilityBatch.model_validate(json.loads(text))
        return parsed.items

    def _build_prompt(
        self,
        articles: list[NewsArticle],
        *,
        team_name: str,
        roster_names: list[str] | None,
    ) -> str:
        lines = [f"Hedef Takım: {team_name}"]
        if roster_names:
            lines.append("Bilinen Kadro Oyuncuları: " + ", ".join(roster_names[:30]))
        lines.append("\nHaberler:")
        for idx, art in enumerate(articles, start=1):
            lines.append(
                f"{idx}. Başlık: {art.title}\n"
                f"   Özet: {art.summary}\n"
                f"   URL: {art.url}\n"
                f"   Tarih: {art.published_utc.isoformat()}"
            )
        lines.append(
            "\nYukarıdaki haberlerden yalnızca hedef takımın futbolcularına ait sakatlık/ceza/dönüş "
            "bilgilerini JSON şemasına uygun olarak çıkar. Somut oyuncu bilgisi yoksa boş liste dön."
        )
        return "\n".join(lines)

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        return "".join(str(p.get("text") or "") for p in parts).strip()
