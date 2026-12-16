# Süper Lig Haftalık Skor Tahmin Sistemi

Python uygulaması **yerelde** çalışır, Docker **sadece PostgreSQL** içindir.

## Kurulum
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env
# .env içine GEMINI_API_KEY değerinizi ekleyin (opsiyonel; yoksa mock kural tabanlı NLP çalışır)
docker compose up -d db          # Docker Desktop açık olmalı
```

## Temel Komutlar
```powershell
# 1. Hızlı deneme (örnek Süper Lig verisi)
.\.venv\Scripts\superlig seed
.\.venv\Scripts\superlig backtest --mode compare
.\.venv\Scripts\superlig predict --mode hybrid

# 2. Canlı ücretsiz ETL (ESPN birincil, SofaScore uyumlu, raw_source_cache önbellekli)
.\.venv\Scripts\superlig etl-sync --provider espn --season 2025-26 --scope formations_only
.\.venv\Scripts\superlig etl-sync --provider espn --season 2026-27 --scope full --include-europe
.\.venv\Scripts\superlig compute-priors
.\.venv\Scripts\superlig cache-stats

# 3. Haber & sakatlık istihbaratı (Google News RSS + Gemini Structured Output) ve Tahmini İlk 11
.\.venv\Scripts\superlig intel-sync --team Galatasaray --llm auto
.\.venv\Scripts\superlig estimated-xi --team Galatasaray

# 4. Tek komutla haftalık uçtan uca akış + Markdown bülten (reports/) + GitHub Pages verisi
.\.venv\Scripts\superlig run-weekly --provider espn --llm auto --mode hybrid
.\.venv\Scripts\superlig export-web --out docs/data/latest.json --mode hybrid
.\.venv\Scripts\superlig evaluate

# 5. Testler (SQLite ile, Docker gerekmez)
.\.venv\Scripts\python -m pytest
```
PostgreSQL olmadan denemek için: `$env:DATABASE_URL="sqlite:///demo.db"`

## GitHub Pages Yayınlama (`docs/`)
1. Web sitesini yerelde önizlemek için:
   ```powershell
   .\.venv\Scripts\python -m http.server 8000 --directory docs
   ```
   Tarayıcıdan `http://localhost:8000` adresini açın.
2. GitHub'da yayınlamak için repoyu push ettikten sonra **Settings → Pages → Build and deployment** altında **Source: Deploy from a branch**, **Branch: `main` / `/docs`** seçin.
3. Her hafta yeni tahminleri siteye yansıtmak için `superlig export-web` çalıştırıp `docs/data/latest.json` dosyasını commit & push etmeniz yeterlidir.

## Haftalık Zamanlama (Cron / Windows Task Scheduler)
Her Perşembe 10:00 UTC (Cuma Süper Lig açılış maçı öncesi) şu komutu tetikleyin:
```powershell
.\.venv\Scripts\superlig run-weekly --provider espn --llm auto --mode hybrid --include-europe
```

## Mimari
| Klasör | Görev |
|---|---|
| `core/` | Ayarlar (`.env`), enum'lar, Türkçe isim normalizasyonu |
| `db/` | SQLAlchemy 2.0 ORM modelleri (`raw_source_cache`, `player_aliases`, `match_market_odds` dahil) ve Alembic |
| `providers/` | Önbellekli HTTP (`CachedHttpClient`), `ESPNProvider`, `SofaScoreProvider`, `RssNewsProvider`, `SeedDataProvider` |
| `nlp/` | Soyut `LLMClient`, `GeminiLLMClient` (Structured Output), `RuleBasedLLMClient`, `EntityMatcher` (RapidFuzz) |
| `features/` | Sezon başı prior, dinlenme günü (Avrupa/Kupa dahil), Tahmini İlk 11, 5 sinyalli `MatchFeatureBuilder` |
| `modeling/` | `DixonColesModel`, `HybridGoalModel` (Residual LightGBM + beraberlik kalibrasyonu), piyasa oranları, Walk-Forward CV |
| `pipelines/` | İdempotent `Ingestor`, `etl`, `intel`, `evaluate`, hata toleranslı `weekly` orkestratör ve Markdown bülten |
