"""Deterministik seed veri sağlayıcısı.

Gerçek scraping olmadan uçtan uca geliştirme ve test için Süper Lig benzeri
sentetik veri üretir. Aynı `seed` değeri her zaman aynı veriyi üretir.

Senaryo (kurgusal):
- 2025-26: 18 takım, 34 hafta, sadece maç / dizilim / xG verisi.
- 2026-27: 3 takım küme düştü, 3 takım yükseldi. `now` tarihine kadar oynanan
  haftalarda tam oyuncu istatistiği, sonraki haftalar fikstür olarak gelir.
- Bazı takımlar Perşembe Avrupa maçı, bazıları Aralık'ta kupa maçı oynar
  (dinlenme günü hesabı için).
- Piyasa oranları, takımların gerçek (gizli) güçlerinden marjlı üretilir;
  yani güçlü bir kıyaslama noktasıdır.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cached_property

import numpy as np
from scipy.stats import poisson

from superlig_predictor.core.enums import AvailabilityStatus, Competition, MatchStatus, SeasonScope
from superlig_predictor.providers.base import SportsDataProvider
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

SEED_NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)

LEAGUE_MEAN_LOG_GOALS = np.log(1.30)
HOME_ADVANTAGE = 0.22


@dataclass(frozen=True)
class SeedTeam:
    name: str
    short: str
    attack: float        # log ölçeği, gizli gerçek güç
    defense: float       # > 0 = daha çok gol yer
    value_m_eur: float
    formations: tuple[str, ...]
    aliases: tuple[str, ...] = ()


TEAMS = [
    SeedTeam("Galatasaray", "GS", 0.45, -0.40, 300, ("4-2-3-1", "4-4-2"), ("Cimbom", "Sarı-Kırmızılılar")),
    SeedTeam("Fenerbahçe", "FB", 0.40, -0.35, 280, ("4-2-3-1", "4-1-4-1"), ("Sarı-Lacivertliler",)),
    SeedTeam("Beşiktaş", "BJK", 0.25, -0.15, 170, ("4-2-3-1", "4-3-3"), ("Kara Kartal", "Siyah-Beyazlılar")),
    SeedTeam("Trabzonspor", "TS", 0.18, -0.12, 110, ("4-2-3-1", "3-4-2-1"), ("Bordo-Mavililer",)),
    SeedTeam("Başakşehir", "IBFK", 0.10, -0.05, 70, ("4-2-3-1", "4-3-3"), ("RAMS Başakşehir",)),
    SeedTeam("Samsunspor", "SAM", 0.08, -0.08, 60, ("4-2-3-1", "4-4-2")),
    SeedTeam("Göztepe", "GÖZ", 0.00, -0.10, 45, ("3-4-2-1", "3-5-2")),
    SeedTeam("Eyüpspor", "EYP", -0.05, 0.00, 40, ("4-2-3-1", "4-4-2")),
    SeedTeam("Kasımpaşa", "KAS", -0.02, 0.10, 35, ("4-2-3-1", "4-1-4-1")),
    SeedTeam("Antalyaspor", "ANT", -0.10, 0.08, 30, ("4-2-3-1", "4-4-2")),
    SeedTeam("Konyaspor", "KON", -0.08, 0.05, 30, ("4-2-3-1", "3-4-2-1")),
    SeedTeam("Alanyaspor", "ALA", -0.05, 0.05, 35, ("4-2-3-1", "4-3-3")),
    SeedTeam("Gaziantep FK", "GFK", -0.10, 0.10, 30, ("4-2-3-1", "3-5-2"), ("Gaziantep",)),
    SeedTeam("Kocaelispor", "KOC", -0.15, 0.05, 28, ("4-1-4-1", "4-2-3-1")),
    SeedTeam("Çaykur Rizespor", "RİZ", -0.08, 0.08, 32, ("4-2-3-1", "4-3-3"), ("Rizespor",)),
    SeedTeam("Gençlerbirliği", "GB", -0.15, 0.12, 25, ("4-4-2", "4-2-3-1")),
    SeedTeam("Kayserispor", "KAY", -0.18, 0.15, 25, ("4-2-3-1", "4-4-2")),
    SeedTeam("Fatih Karagümrük", "KGM", -0.15, 0.18, 22, ("4-2-3-1", "3-5-2"), ("Karagümrük",)),
    # 2026-27'de yükselen takımlar
    SeedTeam("Erzurumspor FK", "ERZ", -0.12, 0.12, 20, ("4-2-3-1", "4-4-2"), ("Erzurumspor",)),
    SeedTeam("Amedspor", "AMD", -0.15, 0.12, 18, ("4-2-3-1", "4-1-4-1")),
    SeedTeam("Bodrum FK", "BOD", -0.18, 0.15, 15, ("4-4-2", "4-2-3-1"), ("Bodrumspor",)),
]
RELEGATED_2526 = {"GB", "KAY", "KGM"}
PROMOTED_2627 = {"ERZ", "AMD", "BOD"}

FOREIGN_TEAMS = ["Ajax", "Porto", "Celtic", "Lyon", "Braga", "Rangers", "Sevilla", "Feyenoord"]
EUROPEAN_TEAMS = {"GS": Competition.CHAMPIONS_LEAGUE, "FB": Competition.CHAMPIONS_LEAGUE,
                  "BJK": Competition.EUROPA_LEAGUE, "TS": Competition.EUROPA_LEAGUE,
                  "IBFK": Competition.CONFERENCE_LEAGUE, "SAM": Competition.CONFERENCE_LEAGUE}
EUROPEAN_ROUNDS = (5, 6, 7, 9, 10, 11, 13, 14)

# Kadro şablonu (20 oyuncu) ve temel ilk 11 mevki dizilimi
SQUAD_POSITIONS = ["GK", "GK", "CB", "CB", "CB", "FB", "FB", "FB", "DM", "DM",
                   "CM", "CM", "AM", "AM", "W", "W", "W", "ST", "ST", "ST"]
XI_SLOTS = ["GK", "CB", "CB", "FB", "FB", "DM", "CM", "AM", "W", "W", "ST"]
XG_WEIGHT = {"GK": 0.0, "CB": 0.03, "FB": 0.03, "DM": 0.03, "CM": 0.06, "AM": 0.12, "W": 0.14, "ST": 0.30}
XA_WEIGHT = {"GK": 0.0, "CB": 0.02, "FB": 0.10, "DM": 0.05, "CM": 0.10, "AM": 0.20, "W": 0.18, "ST": 0.08}

FIRST_NAMES = ["Emre", "Burak", "Mert", "Arda", "Kerem", "Oğuz", "Çağlar", "Uğur", "İsmail", "Barış",
               "Yusuf", "Kaan", "Doğukan", "Ferdi", "Salih", "Orkun", "Ozan", "Abdülkerim", "Halil", "Cenk"]
LAST_NAMES = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Öztürk", "Aydın", "Arslan", "Doğan", "Kılıç",
              "Aslan", "Çetin", "Kara", "Koç", "Kurt", "Özdemir", "Güler", "Akgün", "Bayındır", "Kökçü"]

# Hafta içi maç saatleri (cuma = gün 0), UTC
KICKOFF_SLOTS = [(0, 17), (1, 11), (1, 14), (1, 17), (2, 11), (2, 14), (2, 17), (3, 14), (3, 17)]
INTERNATIONAL_BREAK_AFTER = (4, 8, 12)


def _round_start(season_start: date, round_number: int) -> date:
    breaks = sum(1 for b in INTERNATIONAL_BREAK_AFTER if b < round_number)
    return season_start + timedelta(weeks=round_number - 1 + breaks)


def _round_robin(teams: list[str], rng: np.random.Generator) -> list[list[tuple[str, str]]]:
    """Çember yöntemi ile çift devreli fikstür üretir."""
    ids = list(teams)
    rng.shuffle(ids)
    n = len(ids)
    first_half = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = ids[i], ids[n - 1 - i]
            pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        first_half.append(pairs)
        ids = [ids[0], ids[-1], *ids[1:-1]]
    second_half = [[(away, home) for home, away in rnd] for rnd in first_half]
    return first_half + second_half


def _outcome_probs(lambda_home: float, lambda_away: float) -> tuple[float, float, float, float]:
    goals = np.arange(11)
    matrix = np.outer(poisson.pmf(goals, lambda_home), poisson.pmf(goals, lambda_away))
    matrix /= matrix.sum()
    total = goals[:, None] + goals[None, :]
    return (float(np.tril(matrix, -1).sum()), float(np.trace(matrix)),
            float(np.triu(matrix, 1).sum()), float(matrix[total >= 3].sum()))


class SeedDataProvider(SportsDataProvider):
    source_name = "seed"

    def __init__(self, seed: int = 42, now: datetime = SEED_NOW) -> None:
        self.seed = seed
        self.now = now
        self.rng = np.random.default_rng(seed)
        self._teams = {t.short: t for t in TEAMS}

    # ------------------------------------------------------------------ public API

    def get_seasons(self) -> list[SeasonDTO]:
        return [
            SeasonDTO(code="2025-26", scope=SeasonScope.FORMATIONS_ONLY,
                      start_date=date(2025, 8, 8), end_date=date(2026, 5, 24), is_active=False),
            SeasonDTO(code="2026-27", scope=SeasonScope.FULL,
                      start_date=date(2026, 8, 7), end_date=date(2027, 5, 30), is_active=True),
        ]

    def get_teams(self) -> list[TeamDTO]:
        teams = [TeamDTO(ref=f"team:{t.short}", name=t.name, short_name=t.short,
                         squad_value_eur=t.value_m_eur * 1e6, aliases=list(t.aliases)) for t in TEAMS]
        teams += [TeamDTO(ref=f"team:{name}", name=name, short_name=name[:3].upper(), country="EU")
                  for name in FOREIGN_TEAMS]
        return teams

    def get_players(self) -> list[PlayerDTO]:
        return self._data["players"]

    def get_matches(self) -> list[MatchDTO]:
        return self._data["matches"]

    def get_formations(self) -> list[FormationDTO]:
        return self._data["formations"]

    def get_player_stats(self) -> list[PlayerStatDTO]:
        return self._data["stats"]

    def get_availability(self) -> list[AvailabilityDTO]:
        return self._data["availability"]

    def get_market_odds(self) -> list[OddsDTO]:
        return self._data["odds"]

    # ------------------------------------------------------------------ üretim

    @cached_property
    def _data(self) -> dict[str, list]:
        data: dict[str, list] = {k: [] for k in ("players", "matches", "formations", "stats", "availability", "odds")}
        current_teams = [s for s in self._teams if s not in RELEGATED_2526]
        previous_teams = [s for s in self._teams if s not in PROMOTED_2627]

        # Yaz transfer dönemi: yeni sezonda gerçek güçler biraz değişir.
        strength_2526 = {s: (self._teams[s].attack, self._teams[s].defense) for s in previous_teams}
        strength_2627 = {s: (self._teams[s].attack + self.rng.normal(0, 0.08),
                             self._teams[s].defense + self.rng.normal(0, 0.08)) for s in current_teams}

        squads = self._build_squads(current_teams, data)

        self._simulate_season(data, "2025-26", date(2025, 8, 8), previous_teams, strength_2526, squads=None)
        self._simulate_season(data, "2026-27", date(2026, 8, 7), current_teams, strength_2627, squads=squads)
        self._simulate_european_and_cup(data, current_teams)
        self._build_availability(data, squads)
        return data

    def _build_squads(self, team_shorts: list[str], data: dict) -> dict[str, list[PlayerDTO]]:
        used_names: set[str] = set()
        squads: dict[str, list[PlayerDTO]] = {}
        for short in team_shorts:
            squad = []
            for idx, position in enumerate(SQUAD_POSITIONS):
                while True:
                    name = f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}"
                    if name not in used_names:
                        used_names.add(name)
                        break
                player = PlayerDTO(ref=f"player:{short}:{idx}", team_ref=f"team:{short}", name=name,
                                   position=position, aliases=[name.split()[-1]])
                squad.append(player)
            squads[short] = squad
            data["players"].extend(squad)
        return squads

    def _simulate_season(self, data: dict, season: str, start: date, teams: list[str],
                         strength: dict[str, tuple[float, float]],
                         squads: dict[str, list[PlayerDTO]] | None) -> None:
        for round_idx, pairs in enumerate(_round_robin(teams, self.rng), start=1):
            round_day = _round_start(start, round_idx)
            for slot, (home, away) in enumerate(pairs):
                day_offset, hour = KICKOFF_SLOTS[slot]
                kickoff = datetime.combine(round_day + timedelta(days=day_offset), datetime.min.time(),
                                           tzinfo=UTC) + timedelta(hours=hour)
                match_ref = f"match:{season}:{Competition.SUPER_LIG}:{round_idx}:{home}-{away}"
                lambda_home = float(np.exp(LEAGUE_MEAN_LOG_GOALS + HOME_ADVANTAGE + strength[home][0] + strength[away][1]))
                lambda_away = float(np.exp(LEAGUE_MEAN_LOG_GOALS + strength[away][0] + strength[home][1]))
                match = MatchDTO(ref=match_ref, season_code=season, competition=Competition.SUPER_LIG,
                                 round_number=round_idx, kickoff_utc=kickoff, status=MatchStatus.SCHEDULED,
                                 home_ref=f"team:{home}", away_ref=f"team:{away}")

                if kickoff < self.now:
                    # Önce maçın gerçekleşen xG'si, sonra gol (gol ~ Poisson(xG)).
                    home_xg = round(lambda_home * self.rng.gamma(8, 1 / 8), 2)
                    away_xg = round(lambda_away * self.rng.gamma(8, 1 / 8), 2)
                    match.status = MatchStatus.FINISHED
                    match.home_xg, match.away_xg = home_xg, away_xg
                    match.home_goals = int(self.rng.poisson(home_xg))
                    match.away_goals = int(self.rng.poisson(away_xg))
                    for side, short in (("home", home), ("away", away)):
                        team = self._teams[short]
                        formation = team.formations[0] if self.rng.random() < 0.75 else self.rng.choice(team.formations)
                        data["formations"].append(FormationDTO(match_ref=match_ref, team_ref=f"team:{short}",
                                                               side=side, formation=str(formation)))
                    if squads is not None:
                        self._simulate_player_stats(data, match, squads[home], home_xg, match.home_goals, "home")
                        self._simulate_player_stats(data, match, squads[away], away_xg, match.away_goals, "away")

                data["matches"].append(match)
                if season == "2026-27" and kickoff < self.now + timedelta(days=7):
                    data["odds"].append(self._market_odds(match_ref, kickoff, lambda_home, lambda_away))

    def _simulate_player_stats(self, data: dict, match: MatchDTO, squad: list[PlayerDTO],
                               team_xg: float, team_goals: int, side: str) -> None:
        # İlk 11: her mevkide genelde ilk sıradaki oyuncu, %12 ihtimalle rotasyon.
        by_position: dict[str, list[PlayerDTO]] = {}
        for player in squad:
            by_position.setdefault(player.position, []).append(player)
        starters: list[PlayerDTO] = []
        for slot in XI_SLOTS:
            options = [p for p in by_position[slot] if p not in starters]
            pick = options[1] if len(options) > 1 and self.rng.random() < 0.12 else options[0]
            starters.append(pick)
        bench = [p for p in squad if p not in starters and p.position != "GK"]

        minutes = {p.ref: 90 for p in starters}
        lineup = list(starters)
        for player in starters[1:]:
            if self.rng.random() < 0.27 and bench:
                off_minute = int(self.rng.integers(55, 86))
                sub = bench.pop(int(self.rng.integers(len(bench))))
                minutes[player.ref] = off_minute
                minutes[sub.ref] = 90 - off_minute
                lineup.append(sub)

        xg_share = np.array([XG_WEIGHT[p.position] * minutes[p.ref] for p in lineup], dtype=float)
        xa_share = np.array([XA_WEIGHT[p.position] * minutes[p.ref] for p in lineup], dtype=float)
        xg_share /= xg_share.sum()
        xa_share /= xa_share.sum()
        scorers = self.rng.multinomial(team_goals, xg_share)
        assists = np.zeros(len(lineup), dtype=int)
        for _ in range(team_goals):
            if self.rng.random() < 0.75:
                assists[self.rng.choice(len(lineup), p=xa_share)] += 1
        xg_missing = self.rng.random() < 0.08   # Süper Lig'de bazı maçlarda oyuncu xG'si eksik gelir

        for i, player in enumerate(lineup):
            player_xg = float(team_xg * xg_share[i])
            player_xa = float(team_xg * 0.7 * xa_share[i])
            rating = 6.4 + 0.8 * scorers[i] + 0.5 * assists[i] + self.rng.normal(0, 0.4)
            data["stats"].append(PlayerStatDTO(
                match_ref=match.ref, player_ref=player.ref, team_ref=player.team_ref,
                is_starter=player in starters, minutes_played=minutes[player.ref],
                played_position=player.position, rating=round(float(np.clip(rating, 5.5, 9.8)), 1),
                goals=int(scorers[i]), assists=int(assists[i]),
                xg=None if xg_missing else round(player_xg, 3),
                xa=None if xg_missing else round(player_xa, 3),
                shots=int(self.rng.poisson(player_xg * 8)), key_passes=int(self.rng.poisson(player_xa * 10 + 0.2)),
            ))

    def _simulate_european_and_cup(self, data: dict, current_teams: list[str]) -> None:
        start = date(2026, 8, 7)
        for idx, round_number in enumerate(EUROPEAN_ROUNDS):
            thursday = _round_start(start, round_number) + timedelta(days=6)
            for team_idx, (short, competition) in enumerate(EUROPEAN_TEAMS.items()):
                opponent = FOREIGN_TEAMS[(idx + team_idx) % len(FOREIGN_TEAMS)]
                is_home = (idx + team_idx) % 2 == 0
                hour = 20 if competition == Competition.CHAMPIONS_LEAGUE else 17
                kickoff = datetime.combine(thursday, datetime.min.time(), tzinfo=UTC) + timedelta(hours=hour)
                if competition == Competition.CHAMPIONS_LEAGUE:
                    kickoff -= timedelta(days=1)   # Şampiyonlar Ligi çarşamba
                home_ref, away_ref = (f"team:{short}", f"team:{opponent}") if is_home else (f"team:{opponent}", f"team:{short}")
                data["matches"].append(self._simple_match(f"match:2026-27:{competition}:{idx + 1}:{short}",
                                                          competition, kickoff, home_ref, away_ref))

        # Türkiye Kupası: 2 Aralık 2026 çarşamba, Avrupa'da olmayan takımlar
        cup_teams = [s for s in current_teams if s not in EUROPEAN_TEAMS][:8]
        for i in range(0, len(cup_teams), 2):
            kickoff = datetime(2026, 12, 2, 16, 0, tzinfo=UTC) + timedelta(hours=i)
            home, away = cup_teams[i], cup_teams[i + 1]
            data["matches"].append(self._simple_match(f"match:2026-27:{Competition.TURKISH_CUP}:{home}-{away}",
                                                      Competition.TURKISH_CUP, kickoff, f"team:{home}", f"team:{away}"))

    def _simple_match(self, ref: str, competition: str, kickoff: datetime, home_ref: str, away_ref: str) -> MatchDTO:
        match = MatchDTO(ref=ref, season_code="2026-27", competition=competition, round_number=None,
                         kickoff_utc=kickoff, status=MatchStatus.SCHEDULED, home_ref=home_ref, away_ref=away_ref)
        if kickoff < self.now:
            match.status = MatchStatus.FINISHED
            match.home_goals, match.away_goals = (int(g) for g in self.rng.poisson(1.3, size=2))
        return match

    def _build_availability(self, data: dict, squads: dict[str, list[PlayerDTO]]) -> None:
        observed = self.now - timedelta(days=1)
        cases = [("GS", 17, AvailabilityStatus.INJURED, "2027-01"), ("FB", 12, AvailabilityStatus.SUSPENDED, None),
                 ("BJK", 14, AvailabilityStatus.DOUBTFUL, None), ("TS", 17, AvailabilityStatus.INJURED, "2027-02"),
                 ("SAM", 2, AvailabilityStatus.SUSPENDED, None)]
        for short, squad_idx, status, expected_return in cases:
            player = squads[short][squad_idx]
            data["availability"].append(AvailabilityDTO(
                player_ref=player.ref, team_ref=player.team_ref, player_name=player.name, status=status,
                expected_return=expected_return, confidence=0.9, source_type="seed",
                source_url=f"https://seed.local/news/{short}/{squad_idx}",
                source_summary=f"{player.name} durumu: {status}", observed_at_utc=observed))

    def _market_odds(self, match_ref: str, kickoff: datetime, lambda_home: float, lambda_away: float) -> OddsDTO:
        """Gerçek güçlerden olasılık + gürültü + %6 bahis marjı."""
        p_home, p_draw, p_away, p_over = _outcome_probs(lambda_home, lambda_away)
        noisy = np.array([p_home, p_draw, p_away]) * np.exp(self.rng.normal(0, 0.06, size=3))
        noisy /= noisy.sum()
        margin = 1.06
        captured = min(kickoff - timedelta(hours=3), self.now - timedelta(hours=1))
        return OddsDTO(match_ref=match_ref, bookmaker="seed_market", captured_at_utc=captured,
                       odds_home=round(1 / (noisy[0] * margin), 2), odds_draw=round(1 / (noisy[1] * margin), 2),
                       odds_away=round(1 / (noisy[2] * margin), 2),
                       odds_over_25=round(1 / (p_over * margin), 2), odds_under_25=round(1 / ((1 - p_over) * margin), 2))
