"""SofaScore API adaptörü (Süper Lig unique-tournament/52).

Not: SofaScore bazı ağlarda HTTP 403 / rate-limit döndürebilir. Bu durumda
`CachedHttpClient` `ProviderBlockedError` fırlatır ve `etl-sync` otomatik olarak
ESPN sağlayıcısına düşebilir. Önceden önbelleğe alınmış (veya erişilebilir)
SofaScore JSON yanıtları doğrudan parse edilir ve `expectedGoals`/`expectedAssists`
(xG/xA) alanlarını tam olarak doldurur.
"""

import logging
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

SOFASCORE_BASE = "https://api.sofascore.com/api/v1"
SUPER_LIG_TOURNAMENT_ID = 52

_POS_MAP = {"G": "GK", "D": "CB", "M": "CM", "F": "ST"}


def _map_sofascore_status(status_type: str | None) -> str:
    st = (status_type or "").lower()
    if st == "finished":
        return MatchStatus.FINISHED
    if st in ("postponed", "canceled"):
        return MatchStatus.POSTPONED
    return MatchStatus.SCHEDULED


def parse_sofascore_event(event: dict[str, Any], season_code: str) -> tuple[MatchDTO, TeamDTO, TeamDTO]:
    """Tek bir SofaScore event JSON nesnesini DTO'lara çevirir (test edilebilir saf fonksiyon)."""
    home = event["homeTeam"]
    away = event["awayTeam"]
    home_dto = TeamDTO(
        ref=f"sofascore:team:{home['id']}",
        name=home["name"],
        short_name=(home.get("nameCode") or home["name"][:3]).upper()[:16],
        country="TR",
    )
    away_dto = TeamDTO(
        ref=f"sofascore:team:{away['id']}",
        name=away["name"],
        short_name=(away.get("nameCode") or away["name"][:3]).upper()[:16],
        country="TR",
    )
    status = _map_sofascore_status((event.get("status") or {}).get("type"))
    kickoff = datetime.fromtimestamp(int(event["startTimestamp"]), tz=UTC)
    home_goals = (event.get("homeScore") or {}).get("current") if status == MatchStatus.FINISHED else None
    away_goals = (event.get("awayScore") or {}).get("current") if status == MatchStatus.FINISHED else None

    match_dto = MatchDTO(
        ref=f"sofascore:match:{event['id']}",
        season_code=season_code,
        competition=Competition.SUPER_LIG,
        round_number=(event.get("roundInfo") or {}).get("round"),
        kickoff_utc=kickoff,
        status=status,
        home_ref=home_dto.ref,
        away_ref=away_dto.ref,
        home_goals=int(home_goals) if home_goals is not None else None,
        away_goals=int(away_goals) if away_goals is not None else None,
        home_xg=None,
        away_xg=None,
    )
    return match_dto, home_dto, away_dto


def parse_sofascore_lineups(
    match_ref: str,
    home_ref: str,
    away_ref: str,
    payload: dict[str, Any],
    *,
    include_players: bool = True,
) -> tuple[list[FormationDTO], list[PlayerDTO], list[PlayerStatDTO]]:
    """SofaScore `/event/{id}/lineups` yanıtından dizilim ve oyuncu istatistiklerini çıkarır."""
    formations: list[FormationDTO] = []
    players: list[PlayerDTO] = []
    stats: list[PlayerStatDTO] = []

    for side, team_ref in (("home", home_ref), ("away", away_ref)):
        block = payload.get(side) or {}
        if block.get("formation"):
            formations.append(
                FormationDTO(match_ref=match_ref, team_ref=team_ref, side=side, formation=str(block["formation"]))
            )
        if not include_players:
            continue
        for item in block.get("players") or []:
            p_obj = item.get("player") or {}
            st = item.get("statistics") or {}
            minutes = int(st.get("minutesPlayed") or 0)
            is_starter = not bool(item.get("substitute"))
            if minutes <= 0 and not is_starter:
                continue
            p_ref = f"sofascore:player:{p_obj['id']}"
            pos = _POS_MAP.get(str(item.get("position") or p_obj.get("position") or "M").upper()[:1], "CM")
            players.append(PlayerDTO(ref=p_ref, team_ref=team_ref, name=p_obj["name"], position=pos))
            stats.append(
                PlayerStatDTO(
                    match_ref=match_ref,
                    player_ref=p_ref,
                    team_ref=team_ref,
                    is_starter=is_starter,
                    minutes_played=minutes,
                    played_position=pos,
                    rating=float(st["rating"]) if st.get("rating") is not None else None,
                    goals=int(st.get("goals") or 0),
                    assists=int(st.get("goalAssist") or 0),
                    xg=float(st["expectedGoals"]) if st.get("expectedGoals") is not None else None,
                    xa=float(st["expectedAssists"]) if st.get("expectedAssists") is not None else None,
                    shots=int(st["totalShots"]) if st.get("totalShots") is not None else None,
                    key_passes=int(st["keyPass"]) if st.get("keyPass") is not None else None,
                )
            )
    return formations, players, stats


class SofaScoreProvider(SportsDataProvider):
    source_name = "sofascore"

    def __init__(
        self,
        http: CachedHttpClient,
        season_code: str = "2026-27",
        scope: str = SeasonScope.FULL,
        *,
        max_rounds: int | None = None,
        refresh_cache: bool = False,
    ) -> None:
        self.http = http
        self.season_code = season_code
        self.scope = scope
        self.max_rounds = max_rounds
        self.refresh_cache = refresh_cache

        self._loaded = False
        self._teams: dict[str, TeamDTO] = {}
        self._players: dict[str, PlayerDTO] = {}
        self._matches: dict[str, MatchDTO] = {}
        self._formations: list[FormationDTO] = []
        self._player_stats: list[PlayerStatDTO] = []

    def get_seasons(self) -> list[SeasonDTO]:
        return [
            SeasonDTO(
                code=self.season_code,
                scope=self.scope,
                start_date=date(2026, 8, 1) if self.season_code == "2026-27" else date(2025, 8, 1),
                end_date=date(2027, 6, 15) if self.season_code == "2026-27" else date(2026, 6, 15),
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
        return []

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        seasons_data = self.http.get_json(
            self.source_name,
            "seasons",
            f"tournament:{SUPER_LIG_TOURNAMENT_ID}",
            f"{SOFASCORE_BASE}/unique-tournament/{SUPER_LIG_TOURNAMENT_ID}/seasons",
            refresh=self.refresh_cache,
        )
        short_code = self.season_code.replace("20", "", 1)  # "2026-27" -> "26-27" / "26/27"
        season_id = None
        for item in seasons_data.get("seasons", []):
            year = str(item.get("year") or "")
            if year in (self.season_code, short_code, short_code.replace("-", "/")):
                season_id = item["id"]
                break
        if season_id is None:
            raise ValueError(f"SofaScore'da {self.season_code} sezonu bulunamadı.")

        rounds_data = self.http.get_json(
            self.source_name,
            "rounds",
            f"season:{season_id}",
            f"{SOFASCORE_BASE}/unique-tournament/{SUPER_LIG_TOURNAMENT_ID}/season/{season_id}/rounds",
            refresh=self.refresh_cache,
        )
        rounds = [r["round"] for r in rounds_data.get("rounds", []) if "round" in r]
        if self.max_rounds is not None:
            rounds = rounds[: self.max_rounds]

        for rnd in rounds:
            events_data = self.http.get_json(
                self.source_name,
                "round_events",
                f"season:{season_id}:round:{rnd}",
                f"{SOFASCORE_BASE}/unique-tournament/{SUPER_LIG_TOURNAMENT_ID}/season/{season_id}/events/round/{rnd}",
                refresh=self.refresh_cache,
            )
            for ev in events_data.get("events", []):
                match_dto, home_dto, away_dto = parse_sofascore_event(ev, self.season_code)
                self._teams[home_dto.ref] = home_dto
                self._teams[away_dto.ref] = away_dto
                self._matches[match_dto.ref] = match_dto
                if match_dto.status == MatchStatus.FINISHED:
                    lineups = self.http.get_json(
                        self.source_name,
                        "lineups",
                        f"event:{ev['id']}",
                        f"{SOFASCORE_BASE}/event/{ev['id']}/lineups",
                        refresh=self.refresh_cache,
                    )
                    f_list, p_list, s_list = parse_sofascore_lineups(
                        match_dto.ref,
                        home_dto.ref,
                        away_dto.ref,
                        lineups,
                        include_players=(self.scope == SeasonScope.FULL),
                    )
                    self._formations.extend(f_list)
                    for p in p_list:
                        self._players[p.ref] = p
                    self._player_stats.extend(s_list)
