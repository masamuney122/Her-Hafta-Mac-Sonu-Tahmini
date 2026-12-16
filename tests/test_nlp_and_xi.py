"""Sprint 3 testleri: RSS parser, RapidFuzz Türkçe eşleştirme, LLM Structured Output ve Tahmini İlk 11."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from superlig_predictor.db.models import Player, PlayerAlias, PlayerAvailability, Team
from superlig_predictor.db.session import create_schema, make_engine, session_scope
from superlig_predictor.features.estimated_xi import estimate_starting_xi
from superlig_predictor.nlp.entity_matcher import EntityMatcher
from superlig_predictor.nlp.gemini_client import GeminiLLMClient
from superlig_predictor.nlp.mock_llm import RuleBasedLLMClient
from superlig_predictor.providers.mock_seed import SEED_NOW
from superlig_predictor.providers.rss_news import NewsArticle, build_google_news_rss_url, parse_rss_xml

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Google News</title>
  <item>
    <title>Galatasaray'da Mauro Icardi sakatlandı, derbide yok!</title>
    <link>https://haber.example/gs-icardi</link>
    <description>&lt;p&gt;Yıldız golcü &lt;b&gt;Mauro Icardi&lt;/b&gt; sakatlığı nedeniyle 3 hafta sahalardan uzak kalacak.&lt;/p&gt;</description>
    <pubDate>Tue, 15 Dec 2026 10:00:00 GMT</pubDate>
  </item>
  <item>
    <title>Galatasaray'da Mauro Icardi sakatlandı, derbide yok!</title>
    <link>https://haber.example/gs-icardi</link>
    <description>Tekrarlayan URL tekilleştirilmeli.</description>
  </item>
</channel></rss>"""


def test_rss_url_and_xml_parsing():
    url = build_google_news_rss_url("Fenerbahçe", days=3)
    assert "hl=tr&gl=TR&ceid=TR:tr" in url
    assert "when%3A3d" in url

    articles = parse_rss_xml(SAMPLE_RSS, source="google_rss", team_hint="Galatasaray")
    assert len(articles) == 1
    assert "Mauro Icardi" in articles[0].title
    assert "<p>" not in articles[0].summary
    assert articles[0].published_utc.year == 2026


def test_entity_matcher_turkish_team_and_fuzzy_player(tmp_path):
    eng = make_engine(f"sqlite:///{tmp_path / 'matcher.db'}")
    create_schema(eng)
    with session_scope(eng) as session:
        gs = Team(canonical_name="Galatasaray", short_name="GS", country="TR")
        fb = Team(canonical_name="Fenerbahçe", short_name="FB", country="TR")
        session.add_all([gs, fb])
        session.flush()
        p1 = Player(
            current_team_id=gs.id,
            canonical_name="Abdülkerim Bardakcı",
            normalized_name="abdulkerim bardakci",
            primary_position="CB",
        )
        p2 = Player(
            current_team_id=fb.id,
            canonical_name="İrfan Can Kahveci",
            normalized_name="irfan can kahveci",
            primary_position="AM",
        )
        session.add_all([p1, p2])
        session.flush()

        matcher = EntityMatcher(session)
        # Türkçe karakter eksik / hafif yazım hatalı isim doğru takımda eşleşmeli
        m1 = matcher.match_player("Abdulkerim Bardakçı", gs.id)
        assert m1 is not None and m1.entity_id == p1.id
        # Yanlış takımda aranıyorsa eşleşmemeli (takım filtresi)
        assert matcher.match_player("Abdülkerim Bardakcı", fb.id) is None
        # Fuzzy eşleşme player_aliases tablosuna kaydedilmeli
        m2 = matcher.match_player("Irfan Can Kahveci", fb.id)
        assert m2 is not None and m2.entity_id == p2.id
        m3 = matcher.match_player("Irfan Kahveci", fb.id)
        assert m3 is not None and m3.entity_id == p2.id and m3.method == "fuzzy"
        aliases = session.scalars(select(PlayerAlias).where(PlayerAlias.player_id == p2.id)).all()
        assert any(a.source == "nlp_fuzzy" for a in aliases)


def test_gemini_client_structured_output_and_rule_fallback():
    article = NewsArticle(
        title="Fenerbahçe'de İrfan Can Kahveci sarı kart cezalı!",
        summary="Orta saha oyuncusu gelecek hafta forma giyemeyecek.",
        url="https://haber.example/fb-irfan",
        published_utc=datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
        source="google_rss",
        team_hint="Fenerbahçe",
    )

    # 1) Rule-based fallback
    rule_items = RuleBasedLLMClient().extract_availability(
        [article], team_name="Fenerbahçe", roster_names=["İrfan Can Kahveci", "Mert Müldür"]
    )
    assert len(rule_items) == 1
    assert rule_items[0].status == "suspended"
    assert rule_items[0].player_name == "İrfan Can Kahveci"

    # 2) Gemini Structured Output (mock transport)
    fake_json = {
        "items": [
            {
                "player_name": "İrfan Can Kahveci",
                "team_name": "Fenerbahçe",
                "status": "suspended",
                "expected_return": "18. hafta",
                "confidence": 0.92,
                "source_url": article.url,
                "source_summary": "Sarı kart cezası nedeniyle yok.",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["generationConfig"]["responseMimeType"] == "application/json"
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(fake_json)}]}}]},
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    gemini = GeminiLLMClient(api_key="test-key", model="gemini-2.5-flash", client=mock_http)
    items = gemini.extract_availability([article], team_name="Fenerbahçe", roster_names=["İrfan Can Kahveci"])
    assert len(items) == 1
    assert items[0].status == "suspended" and items[0].confidence == pytest.approx(0.92)


def test_estimated_xi_replaces_injured_and_respects_cutoff(engine):
    with session_scope(engine) as session:
        gs = session.scalars(select(Team).where(Team.short_name == "GS")).one()
        bjk = session.scalars(select(Team).where(Team.short_name == "BJK")).one()

        # Seed'de GS'nin as forveti sakat (observed_at = SEED_NOW - 1 gün)
        xi_gs = estimate_starting_xi(session, gs.id, cutoff_utc=SEED_NOW)
        assert len(xi_gs.starters) == 11
        assert xi_gs.formation in ("4-2-3-1", "4-4-2")
        assert len(xi_gs.missing_starters) >= 1
        missing = xi_gs.missing_starters[0]
        assert missing.status == "injured"
        assert missing.replacement_id is not None
        starter_ids = {s.player_id for s in xi_gs.starters}
        assert missing.player_id not in starter_ids
        assert missing.replacement_id in starter_ids

        # Seed'de BJK'nin bir oyuncusu doubtful -> 0.50 olasılıkla 11'de kalmalı
        xi_bjk = estimate_starting_xi(session, bjk.id, cutoff_utc=SEED_NOW)
        assert any(s.status == "doubtful" and s.play_probability == pytest.approx(0.50) for s in xi_bjk.starters)

        # Veri sızıntısı koruması: sakatlık haberinden ÖNCEKİ cutoff'ta oyuncu hâlâ ilk 11'de olmalı!
        earlier_cutoff = SEED_NOW - timedelta(days=2)
        xi_before_news = estimate_starting_xi(session, gs.id, cutoff_utc=earlier_cutoff)
        assert len(xi_before_news.missing_starters) == 0
        assert any(s.player_id == missing.player_id for s in xi_before_news.starters)
