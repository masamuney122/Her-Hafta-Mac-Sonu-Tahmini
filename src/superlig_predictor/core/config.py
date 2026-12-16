"""Uygulama ayarları (.env dosyasından veya ortam değişkenlerinden okunur)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://superlig:superlig_dev_pass@localhost:5432/superlig_db"

    league_code: str = "TR_SL"
    current_season: str = "2026-27"
    previous_season: str = "2025-26"

    # --- Dixon-Coles ---
    dc_half_life_days: float = 60.0      # Son 5-6 hafta maçları daha baskın ağırlık taşır
    dc_prior_sd: float = 0.22            # Sezon başı prior'ına bağlılık (küçük = daha sıkı)
    xg_target_weight: float = 0.65       # Hedef = 0.65 * xG + 0.35 * gol
    max_goals: int = 5                   # Kaydedilen skor matrisi 0-0 .. 5-5

    # --- Sezon başı prior ---
    prior_carryover: float = 0.65        # Geçen sezon gücünün yeni sezona taşınan oranı
    prior_value_weight: float = 0.10     # log(kadro değeri / lig medyanı) katsayısı

    # --- HTTP & Ham Önbellek ---
    http_timeout_seconds: float = 20.0
    http_jitter_min_seconds: float = 2.0
    http_jitter_max_seconds: float = 5.0
    http_max_retries: int = 3
    http_user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    # --- NLP / LLM & Sakatlık İstihbaratı ---
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    entity_match_threshold: float = 82.0
    availability_lookback_days: int = 14
    availability_min_confidence: float = 0.50

    # --- İki Aşamalı ML (Dixon-Coles + Residual LightGBM) ---
    lgbm_min_train_matches: int = 50
    lgbm_max_blend_weight: float = 0.50
    formation_prior_strength: float = 8.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
