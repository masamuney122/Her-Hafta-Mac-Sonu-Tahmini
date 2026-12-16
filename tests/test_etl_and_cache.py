"""Sprint 2 testleri: ham önbellek idempotency, ESPN & SofaScore parser'ları ve 403 fallback."""

import httpx
import pytest
from sqlalchemy import func, select

from superlig_predictor.core.enums import SeasonScope
from superlig_predictor.db.models import Match, MatchFormation, PlayerMatchStat, RawSourceCache
from superlig_predictor.db.session import create_schema, make_engine, session_scope
from superlig_predictor.pipelines.ingest import Ingestor
from superlig_predictor.providers.espn import ESPNProvider, map_espn_position
from superlig_predictor.providers.http_client import CachedHttpClient, ProviderBlockedError
from superlig_predictor.providers.sofascore import parse_sofascore_event, parse_sofascore_lineups


def _fresh_engine(tmp_path):
    eng = make_engine(f"sqlite:///{tmp_path / 'etl_test.db'}")
    create_schema(eng)
    return eng


def test_raw_cache_idempotency_zero_second_request(tmp_path):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"ok": True, "url": str(request.url)})

    eng = _fresh_engine(tmp_path)
    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    with session_scope(eng) as session:
        http = CachedHttpClient(session, client=mock_client, jitter_range=(0.0, 0.0))
        first = http.get_json("espn", "scoreboard", "tur.1:20260822", "https://example.test/sb")
        second = http.get_json("espn", "scoreboard", "tur.1:20260822", "https://example.test/sb")
        assert first == second == {"ok": True, "url": "https://example.test/sb"}
        assert calls == 1
        assert http.network_requests == 1
        assert http.cache_hits == 1
        assert session.scalar(select(func.count(RawSourceCache.id))) == 1


def test_http_403_raises_provider_blocked_error(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"code": 403, "reason": "Forbidden"}})

    eng = _fresh_engine(tmp_path)
    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    with session_scope(eng) as session:
        http = CachedHttpClient(session, client=mock_client, jitter_range=(0.0, 0.0))
        with pytest.raises(ProviderBlockedError):
            http.get_json("sofascore", "seasons", "t:52", "https://api.sofascore.com/api/v1/unique-tournament/52/seasons")


def test_espn_provider_full_and_formations_only(tmp_path):
    calendar_payload = {"leagues": [{"calendar": ["2026-08-22T07:00Z"]}]}
    scoreboard_payload = {
        "events": [
            {
                "id": "9001",
                "date": "2026-08-22T16:00Z",
                "status": {"type": {"name": "STATUS_FULL_TIME"}},
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": "home", "score": "2", "team": {"id": "10", "displayName": "Galatasaray", "abbreviation": "GS"}},
                            {"homeAway": "away", "score": "1", "team": {"id": "20", "displayName": "Fenerbahçe", "abbreviation": "FB"}},
                        ]
                    }
                ],
            }
        ]
    }
    summary_payload = {
        "rosters": [
            {
                "homeAway": "home",
                "formation": "4-2-3-1",
                "team": {"id": "10", "displayName": "Galatasaray", "abbreviation": "GS"},
                "roster": [
                    {
                        "starter": True,
                        "subbedOut": True,
                        "position": {"abbreviation": "CD-L"},
                        "athlete": {"id": "101", "displayName": "Abdülkerim Bardakcı"},
                        "plays": [{"substitution": True, "clock": {"displayValue": "78'"}}],
                        "stats": [{"name": "totalGoals", "value": 1}, {"name": "totalShots", "value": 2}],
                    },
                    {
                        "starter": False,
                        "subbedIn": True,
                        "position": {"abbreviation": "CF"},
                        "athlete": {"id": "102", "displayName": "Barış Alper Yılmaz"},
                        "plays": [{"substitution": True, "clock": {"displayValue": "78'"}}],
                        "stats": [{"name": "goalAssists", "value": 1}],
                    },
                ],
            },
            {
                "homeAway": "away",
                "formation": "4-3-3",
                "team": {"id": "20", "displayName": "Fenerbahçe", "abbreviation": "FB"},
                "roster": [],
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "summary?event=9001" in url:
            return httpx.Response(200, json=summary_payload)
        if "dates=20260822" in url:
            return httpx.Response(200, json=scoreboard_payload)
        return httpx.Response(200, json=calendar_payload)

    eng = _fresh_engine(tmp_path)
    mock_client = httpx.Client(transport=httpx.MockTransport(handler))

    # 1) Full scope: maç + dizilim + oyuncu istatistikleri
    with session_scope(eng) as session:
        http = CachedHttpClient(session, client=mock_client, jitter_range=(0.0, 0.0))
        provider = ESPNProvider(http, season_code="2026-27", scope=SeasonScope.FULL)
        report = Ingestor(session, provider).run()
        assert report.counts["matches"] == 1
        assert report.counts["formations"] == 2
        assert report.counts["player_match_stats"] == 2
        assert report.missing_player_xg_matches == 1

        stats = {s.minutes_played: s for s in session.scalars(select(PlayerMatchStat)).all()}
        assert 78 in stats and stats[78].is_starter and stats[78].played_position == "CB" and stats[78].goals == 1
        assert 12 in stats and not stats[12].is_starter and stats[12].played_position == "ST" and stats[12].assists == 1

    # 2) Formations-only scope (2025-26): oyuncu istatistiği çekilmez, ikinci çalışmada cache hit!
    with session_scope(eng) as session:
        http = CachedHttpClient(session, client=mock_client, jitter_range=(0.0, 0.0))
        provider = ESPNProvider(http, season_code="2025-26", scope=SeasonScope.FORMATIONS_ONLY)
        assert provider.get_player_stats() == []
        assert len(provider.get_formations()) == 2
        assert session.scalar(select(func.count(Match.id))) == 1
        assert session.scalar(select(func.count(MatchFormation.id))) == 2


def test_sofascore_parsers_extract_xg_and_nullable_fields():
    event = {
        "id": 123456,
        "startTimestamp": 1787414400,
        "roundInfo": {"round": 3},
        "status": {"type": "finished"},
        "homeTeam": {"id": 3061, "name": "Galatasaray", "nameCode": "GAL"},
        "awayTeam": {"id": 3052, "name": "Beşiktaş", "nameCode": "BJK"},
        "homeScore": {"current": 2},
        "awayScore": {"current": 0},
    }
    match_dto, home_dto, away_dto = parse_sofascore_event(event, "2026-27")
    assert match_dto.round_number == 3
    assert match_dto.home_goals == 2 and match_dto.away_goals == 0

    lineups = {
        "home": {
            "formation": "4-2-3-1",
            "players": [
                {
                    "player": {"id": 77, "name": "Mauro Icardi", "position": "F"},
                    "substitute": False,
                    "statistics": {
                        "minutesPlayed": 90,
                        "rating": 8.4,
                        "goals": 2,
                        "goalAssist": 0,
                        "expectedGoals": 1.35,
                        "expectedAssists": 0.12,
                        "totalShots": 5,
                        "keyPass": 2,
                    },
                }
            ],
        },
        "away": {
            "formation": "4-3-3",
            "players": [
                {
                    "player": {"id": 88, "name": "Mert Günok", "position": "G"},
                    "substitute": False,
                    "statistics": {"minutesPlayed": 90, "rating": 6.8},  # xG/xA eksik (nullable)
                }
            ],
        },
    }
    formations, players, stats = parse_sofascore_lineups(match_dto.ref, home_dto.ref, away_dto.ref, lineups)
    assert len(formations) == 2
    assert len(players) == 2
    assert stats[0].xg == pytest.approx(1.35) and stats[0].xa == pytest.approx(0.12) and stats[0].key_passes == 2
    assert stats[1].xg is None and stats[1].xa is None and stats[1].played_position == "GK"


def test_espn_position_mapping():
    assert map_espn_position("G") == "GK"
    assert map_espn_position("CD-L") == "CB"
    assert map_espn_position("RB") == "FB"
    assert map_espn_position("CDM") == "DM"
    assert map_espn_position("LW") == "W"
    assert map_espn_position("CF") == "ST"
