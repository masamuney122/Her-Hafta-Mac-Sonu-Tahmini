"""ESPN açık futbol API'si (site.api.espn.com) adaptörü.

Süper Lig (`tur.1`) için ücretsiz, anahtarsız ve anti-bot engeli olmadan:
- 2026-27 (tam veri: maçlar, dizilimler, ilk 11, oyuncu istatistikleri)
- 2025-26 (hafif veri: yalnızca maçlar ve dizilimler — `scope="formations_only"`)
- Opsiyonel Avrupa kupası fikstürleri (`uefa.champions`, `uefa.europa`, `uefa.europa.conf`)
  ile Türk takımlarının gerçek dinlenme günleri (`rest_days`).

Tüm HTTP yanıtları `CachedHttpClient` üzerinden `raw_source_cache` tablosuna yazılır.
"""

import logging
import re
from datetime import UTC, date, datetime
from typing import Any

from superlig_predictor.core.enums import Competition, MatchStatus, SeasonScope
from superlig_predictor.providers.base import SportsDataProvider
from superlig_predictor.providers.http_client import CachedHttpClient
from superlig_predictor.providers.schemas import (
    AvailabilityDTO,
    FormationDTO,
    MatchDTO,
    OddsDTO,
    PlayerDTO,
    PlayerStatDTO,
    SeasonDTO,
    TeamDTO,
)

log = logging.getLogger(__name__)

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SUPER_LIG_SLUG = "tur.1"

# Sezon takvimini keşfetmek için güvenli referans tarihleri
SEASON_PROBE_DATES = {
    "2025-26": "20250914",
    "2026-27": "20261018",
}

SEASON_BOUNDS = {
    "2025-26": (date(2025, 8, 1), date(2026, 6, 15)),
    "2026-27": (date(2026, 8, 1), date(2027, 6, 15)),
}

EUROPEAN_SLUGS = {
    "uefa.champions": Competition.CHAMPIONS_LEAGUE,
    "uefa.europa": Competition.EUROPA_LEAGUE,
    "uefa.europa.conf": Competition.CONFERENCE_LEAGUE,
}

_MINUTE_RE = re.compile(r"(\d+)")


def map_espn_position(raw: str | None) -> str:
    """ESPN pozisyon kısaltmasını sistemin 8 ana mevkisine eşler."""
    if not raw:
        return "CM"
    token = raw.upper().split("-")[0].strip()
    if token in ("G", "GK"):
        return "GK"
    if token in ("CD", "CB", "SW", "D"):
        return "CB"
    if token in ("LB", "RB", "WB", "LWB", "RWB", "FB"):
        return "FB"
    if token in ("DM", "CDM"):
        return "DM"
    if token in ("CM", "M", "MF"):
        return "CM"
    if token in ("AM", "CAM"):
        return "AM"
    if token in ("LW", "RW", "LM", "RM", "LF", "RF", "W"):
        return "W"
    if token in ("F", "CF", "ST", "FW"):
        return "ST"
    return "CM"


def _parse_clock_minute(clock_text: str | None) -> int | None:
    if not clock_text:
        return None
    match = _MINUTE_RE.search(clock_text)
    if not match:
        return None
    return min(int(match.group(1)), 90)


def _compute_minutes_played(roster_entry: dict[str, Any]) -> int:
    is_starter = bool(roster_entry.get("starter"))
    subbed_in = bool(roster_entry.get("subbedIn"))
    subbed_out = bool(roster_entry.get("subbedOut"))
    if not is_starter and not subbed_in:
        return 0

    sub_minutes = [
        _parse_clock_minute(play.get("clock", {}).get("displayValue"))
        for play in roster_entry.get("plays", [])
        if play.get("substitution")
    ]
    sub_minutes = [m for m in sub_minutes if m is not None]

    if is_starter:
        return max(1, sub_minutes[0]) if subbed_out and sub_minutes else 90
    in_minute = sub_minutes[0] if sub_minutes else 75
    return max(1, 90 - in_minute)


def _parse_status(status_name: str | None) -> str:
    name = (status_name or "").upper()
    if name in ("STATUS_FULL_TIME", "STATUS_FINAL", "STATUS_FINAL_AET", "STATUS_FINAL_PEN"):
        return MatchStatus.FINISHED
    if name in ("STATUS_POSTPONED", "STATUS_CANCELED"):
        return MatchStatus.POSTPONED
    return MatchStatus.SCHEDULED


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.astimezone(UTC)


def _stat_map(roster_entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in roster_entry.get("stats", []):
        name = item.get("name")
        value = item.get("value")
        if name is not None and value is not None:
            try:
                out[name] = float(value)
            except (TypeError, ValueError):
                continue
    return out


class ESPNProvider(SportsDataProvider):
    source_name = "espn"

    def __init__(
        self,
        http: CachedHttpClient,
        season_code: str = "2026-27",
        scope: str = SeasonScope.FULL,
        *,
        max_matchdays: int | None = None,
        up_to_date: str | None = None,
        include_europe: bool = False,
        refresh_cache: bool = False,
    ) -> None:
        self.http = http
        self.season_code = season_code
        self.scope = scope
        self.max_matchdays = max_matchdays
        self.up_to_date = up_to_date
        self.include_europe = include_europe
        self.refresh_cache = refresh_cache

        self._loaded = False
        self._teams: dict[str, TeamDTO] = {}
        self._players: dict[str, PlayerDTO] = {}
        self._matches: dict[str, MatchDTO] = {}
        self._formations: list[FormationDTO] = []
        self._player_stats: list[PlayerStatDTO] = []
        self._odds: list[OddsDTO] = []

    # ------------------------------------------------------------------ SportsDataProvider API

    def get_seasons(self) -> list[SeasonDTO]:
        start_d, end_d = SEASON_BOUNDS.get(self.season_code, (date(2026, 8, 1), date(2027, 6, 15)))
        return [
            SeasonDTO(
                code=self.season_code,
                scope=self.scope,
                start_date=start_d,
                end_date=end_d,
                is_active=(self.season_code == "2026-27"),
            )
        ]

    def get_teams(self) -> list[TeamDTO]:
        self._ensure_loaded()
        return list(self._teams.values())

    def get_players(self) -> list[PlayerDTO]:
        self._ensure_loaded()
        return list(self._players.values())

    def get_matches(self) -> list[MatchDTO]:
        self._ensure_loaded()
        return list(self._matches.values())

    def get_formations(self) -> list[FormationDTO]:
        self._ensure_loaded()
        return self._formations

    def get_player_stats(self) -> list[PlayerStatDTO]:
        self._ensure_loaded()
        return self._player_stats

    def get_availability(self) -> list[AvailabilityDTO]:
        return []

    def get_market_odds(self) -> list[OddsDTO]:
        self._ensure_loaded()
        return self._odds

    # ------------------------------------------------------------------ yükleme akışı

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._load_super_lig()
        if self.include_europe and self.season_code == "2026-27":
            self._load_european_fixtures()

    def _load_super_lig(self) -> None:
        probe_date = SEASON_PROBE_DATES.get(self.season_code)
        probe_url = f"{ESPN_BASE}/{SUPER_LIG_SLUG}/scoreboard"
        if probe_date:
            probe_url += f"?dates={probe_date}"

        probe_payload = self.http.get_json(
            self.source_name,
            "calendar",
            f"{SUPER_LIG_SLUG}:{self.season_code}",
            probe_url,
            refresh=self.refresh_cache,
            ttl_hours=12.0 if self.season_code == "2026-27" else None,
        )
        calendar = probe_payload.get("leagues", [{}])[0].get("calendar", [])
        matchdays = sorted({day[:10].replace("-", "") for day in calendar if isinstance(day, str)})
        if self.up_to_date is not None:
            limit_key = self.up_to_date.replace("-", "")
            matchdays = [d for d in matchdays if d <= limit_key]
        if self.max_matchdays is not None:
            matchdays = matchdays[: self.max_matchdays]

        log.info("ESPN %s (%s): %d maç günü taranıyor...", self.season_code, self.scope, len(matchdays))
        for yyyymmdd in matchdays:
            sb = self.http.get_json(
                self.source_name,
                "scoreboard",
                f"{SUPER_LIG_SLUG}:{yyyymmdd}",
                f"{ESPN_BASE}/{SUPER_LIG_SLUG}/scoreboard?dates={yyyymmdd}",
                refresh=self.refresh_cache,
                ttl_hours=6.0 if yyyymmdd >= datetime.now(UTC).strftime("%Y%m%d") else None,
            )
            for event in sb.get("events", []):
                self._parse_event(event, Competition.SUPER_LIG, fetch_summary=True)
            self.http.mark_parsed(self.source_name, "scoreboard", f"{SUPER_LIG_SLUG}:{yyyymmdd}")

        self._assign_league_rounds()

    def _load_european_fixtures(self) -> None:
        """Yalnızca Süper Lig takımlarının oynadığı Avrupa maçlarını hafif fikstür olarak ekler."""
        known_team_refs = set(self._teams.keys())
        if not known_team_refs:
            return

        for slug, comp_code in EUROPEAN_SLUGS.items():
            try:
                probe = self.http.get_json(
                    self.source_name,
                    "calendar",
                    f"{slug}:{self.season_code}",
                    f"{ESPN_BASE}/{slug}/scoreboard",
                    refresh=self.refresh_cache,
                    ttl_hours=24.0,
                )
            except Exception as exc:
                log.warning("Avrupa fikstürü alınamadı (%s): %s", slug, exc)
                continue

            calendar = probe.get("leagues", [{}])[0].get("calendar", [])
            days = sorted({d[:10].replace("-", "") for d in calendar if isinstance(d, str)})
            if self.max_matchdays is not None:
                days = days[: self.max_matchdays]

            for yyyymmdd in days:
                sb = self.http.get_json(
                    self.source_name,
                    "scoreboard",
                    f"{slug}:{yyyymmdd}",
                    f"{ESPN_BASE}/{slug}/scoreboard?dates={yyyymmdd}",
                    refresh=self.refresh_cache,
                    ttl_hours=24.0,
                )
                for event in sb.get("events", []):
                    comp = (event.get("competitions") or [{}])[0]
                    team_refs = {f"espn:team:{c['team']['id']}" for c in comp.get("competitors", []) if c.get("team")}
                    if team_refs & known_team_refs:
                        self._parse_event(event, comp_code, fetch_summary=False)

    def _parse_event(self, event: dict[str, Any], competition: str, *, fetch_summary: bool) -> None:
        event_id = str(event["id"])
        match_ref = f"espn:match:{event_id}"
        comp = (event.get("competitions") or [{}])[0]
        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            return

        home_ref = self._register_team(home["team"], country="TR" if competition == Competition.SUPER_LIG else "EU")
        away_ref = self._register_team(away["team"], country="TR" if competition == Competition.SUPER_LIG else "EU")
        status = _parse_status(event.get("status", {}).get("type", {}).get("name"))
        kickoff = _parse_iso_utc(event["date"])

        home_goals = int(home["score"]) if status == MatchStatus.FINISHED and str(home.get("score", "")).isdigit() else None
        away_goals = int(away["score"]) if status == MatchStatus.FINISHED and str(away.get("score", "")).isdigit() else None

        self._matches[match_ref] = MatchDTO(
            ref=match_ref,
            season_code=self.season_code,
            competition=competition,
            round_number=None,
            kickoff_utc=kickoff,
            status=status,
            home_ref=home_ref,
            away_ref=away_ref,
            home_goals=home_goals,
            away_goals=away_goals,
            home_xg=None,
            away_xg=None,
        )

        # Yalnızca henüz başlamamış maçların ön-maç oranlarını al (veri sızıntısı önleme).
        if status == MatchStatus.SCHEDULED:
            self._extract_prematch_odds(match_ref, comp.get("odds") or [], kickoff)

        if fetch_summary and status == MatchStatus.FINISHED:
            summary = self.http.get_json(
                self.source_name,
                "match_summary",
                f"{SUPER_LIG_SLUG}:{event_id}",
                f"{ESPN_BASE}/{SUPER_LIG_SLUG}/summary?event={event_id}",
                refresh=self.refresh_cache,
            )
            self._parse_match_summary(match_ref, summary)
            self.http.mark_parsed(self.source_name, "match_summary", f"{SUPER_LIG_SLUG}:{event_id}")

    def _register_team(self, team_obj: dict[str, Any], *, country: str) -> str:
        team_ref = f"espn:team:{team_obj['id']}"
        if team_ref not in self._teams:
            name = team_obj.get("displayName") or team_obj.get("name") or f"Team {team_obj['id']}"
            short = (team_obj.get("abbreviation") or name[:3]).upper()[:16]
            aliases = [v for v in {team_obj.get("shortDisplayName"), team_obj.get("name")} if v and v != name]
            self._teams[team_ref] = TeamDTO(
                ref=team_ref,
                name=name,
                short_name=short,
                country=country,
                aliases=aliases,
            )
        return team_ref

    def _parse_match_summary(self, match_ref: str, summary: dict[str, Any]) -> None:
        rosters = summary.get("rosters") or []
        for side_block in rosters:
            side = side_block.get("homeAway")
            team_obj = side_block.get("team") or {}
            if side not in ("home", "away") or "id" not in team_obj:
                continue
            team_ref = self._register_team(team_obj, country="TR")
            formation = side_block.get("formation")
            if formation:
                self._formations.append(
                    FormationDTO(match_ref=match_ref, team_ref=team_ref, side=side, formation=str(formation))
                )

            if self.scope != SeasonScope.FULL:
                continue

            for entry in side_block.get("roster") or []:
                athlete = entry.get("athlete") or {}
                if "id" not in athlete:
                    continue
                minutes = _compute_minutes_played(entry)
                if minutes <= 0 and not entry.get("starter"):
                    continue

                player_ref = f"espn:player:{athlete['id']}"
                pos = map_espn_position((entry.get("position") or {}).get("abbreviation"))
                name = athlete.get("displayName") or athlete.get("fullName") or f"Player {athlete['id']}"
                if player_ref not in self._players:
                    short_name = athlete.get("shortName")
                    aliases = [short_name] if short_name and short_name != name else []
                    self._players[player_ref] = PlayerDTO(
                        ref=player_ref, team_ref=team_ref, name=name, position=pos, aliases=aliases
                    )

                stats = _stat_map(entry)
                self._player_stats.append(
                    PlayerStatDTO(
                        match_ref=match_ref,
                        player_ref=player_ref,
                        team_ref=team_ref,
                        is_starter=bool(entry.get("starter")),
                        minutes_played=minutes,
                        played_position=pos,
                        rating=None,
                        goals=int(stats.get("totalGoals", 0)),
                        assists=int(stats.get("goalAssists", 0)),
                        xg=None,
                        xa=None,
                        shots=int(stats["totalShots"]) if "totalShots" in stats else None,
                        key_passes=None,
                    )
                )

    def _extract_prematch_odds(self, match_ref: str, odds_list: list[Any], kickoff: datetime) -> None:
        now = datetime.now(UTC)
        captured = min(now, kickoff)
        for item in odds_list:
            if not isinstance(item, dict):
                continue
            provider_name = (item.get("provider") or {}).get("name") or "espn_odds"
            h_val = ((item.get("homeTeamOdds") or {}).get("odds") or {}).get("value")
            d_val = (item.get("drawOdds") or {}).get("value")
            a_val = ((item.get("awayTeamOdds") or {}).get("odds") or {}).get("value")
            if all(isinstance(v, (int, float)) and v > 1.01 for v in (h_val, d_val, a_val)):
                self._odds.append(
                    OddsDTO(
                        match_ref=match_ref,
                        bookmaker=str(provider_name)[:40],
                        captured_at_utc=captured,
                        odds_home=float(h_val),
                        odds_draw=float(d_val),
                        odds_away=float(a_val),
                    )
                )
                break

    def _assign_league_rounds(self) -> None:
        """ESPN Türkiye Süper Lig için hafta numarası dönmediğinde kronolojik hafta atar."""
        league_matches = sorted(
            (m for m in self._matches.values() if m.competition == Competition.SUPER_LIG),
            key=lambda m: m.kickoff_utc,
        )
        team_counts: dict[str, int] = {}
        for match in league_matches:
            rnd = max(team_counts.get(match.home_ref, 0), team_counts.get(match.away_ref, 0)) + 1
            match.round_number = rnd
            team_counts[match.home_ref] = team_counts.get(match.home_ref, 0) + 1
            team_counts[match.away_ref] = team_counts.get(match.away_ref, 0) + 1
