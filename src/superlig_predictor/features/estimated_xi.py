"""Tahmini İlk 11 motoru (point-in-time / veri sızıntısız).

Yöntem:
1. Takımın `cutoff_utc` anından ÖNCE bitmiş son 3-5 Süper Lig maçındaki ilk 11
   alışkanlığını çıkarır (1 kaleci + 10 saha oyuncusu, başlama sayısı ve dakika bazlı).
2. `cutoff_utc` öncesi güncel `player_availability` kayıtlarını (son 14 gün) okur.
3. Kesin eksik (`injured`, `suspended`, `excluded`) as oyuncuları çıkarıp yerine
   aynı mevkide (yoksa en yakın uyumlu mevkide) en çok süre alan uygun yedeği koyar.
4. `doubtful` oyuncuları ilk 11'de tutup `play_probability = 0.50` ve beklenen yedeği
   işaretler (Sprint 4'te olasılıksal Lineup Drop-off hesabı için).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.core.enums import AvailabilityStatus, Competition, MatchStatus
from superlig_predictor.db.models import Match, MatchFormation, Player, PlayerAvailability, PlayerMatchStat, Season
from superlig_predictor.nlp.schemas import STATUS_PLAY_PROBABILITY

UNAVAILABLE_STATUSES = {
    AvailabilityStatus.INJURED,
    AvailabilityStatus.SUSPENDED,
    AvailabilityStatus.EXCLUDED,
}

# Aynı mevkide yedek bulunamazsa bakılacak uyumlu mevkiler (sırayla)
COMPATIBLE_POSITIONS: dict[str, tuple[str, ...]] = {
    "GK": ("GK",),
    "CB": ("CB", "FB", "DM"),
    "FB": ("FB", "CB", "W", "DM"),
    "DM": ("DM", "CM", "CB"),
    "CM": ("CM", "DM", "AM"),
    "AM": ("AM", "CM", "W", "ST"),
    "W": ("W", "AM", "ST", "FB"),
    "ST": ("ST", "W", "AM"),
}


@dataclass
class LineupSlot:
    player_id: int
    player_name: str
    position: str
    play_probability: float
    status: str                  # available | doubtful | substituted_in
    recent_starts: int
    season_minutes: int
    replaces_player_id: int | None = None
    replaces_player_name: str | None = None


@dataclass
class MissingStarter:
    player_id: int
    player_name: str
    position: str
    status: str
    confidence: float
    replacement_id: int | None
    replacement_name: str | None


@dataclass
class EstimatedLineup:
    team_id: int
    cutoff_utc: datetime
    formation: str | None
    matches_sampled: int
    starters: list[LineupSlot] = field(default_factory=list)
    missing_starters: list[MissingStarter] = field(default_factory=list)


def _latest_availability_map(
    session: Session,
    team_id: int,
    cutoff_utc: datetime,
    *,
    lookback_days: int,
    min_confidence: float,
) -> dict[int, PlayerAvailability]:
    earliest = cutoff_utc - timedelta(days=lookback_days)
    rows = session.scalars(
        select(PlayerAvailability)
        .where(
            PlayerAvailability.team_id == team_id,
            PlayerAvailability.player_id.is_not(None),
            PlayerAvailability.observed_at_utc < cutoff_utc,
            PlayerAvailability.observed_at_utc >= earliest,
            PlayerAvailability.confidence >= min_confidence,
        )
        .order_by(desc(PlayerAvailability.observed_at_utc), desc(PlayerAvailability.confidence))
    ).all()

    latest: dict[int, PlayerAvailability] = {}
    for row in rows:
        if row.player_id not in latest:
            latest[row.player_id] = row
    return latest


def estimate_starting_xi(
    session: Session,
    team_id: int,
    cutoff_utc: datetime | None = None,
    *,
    window_matches: int = 5,
    settings: Settings | None = None,
) -> EstimatedLineup:
    settings = settings or get_settings()
    cutoff = cutoff_utc or datetime.now(UTC)

    # 1) Aktif sezondaki cutoff öncesi bitmiş lig maçları
    season_match_ids = list(
        session.scalars(
            select(Match.id)
            .join(Season, Season.id == Match.season_id)
            .where(
                Season.code == settings.current_season,
                Match.competition_code == Competition.SUPER_LIG,
                Match.status == MatchStatus.FINISHED,
                Match.kickoff_utc < cutoff,
                (Match.home_team_id == team_id) | (Match.away_team_id == team_id),
            )
            .order_by(desc(Match.kickoff_utc))
        ).all()
    )
    recent_match_ids = season_match_ids[:window_matches]

    # Ana dizilim alışkanlığı
    formation = None
    if recent_match_ids:
        formations = list(
            session.scalars(
                select(MatchFormation.formation).where(
                    MatchFormation.team_id == team_id, MatchFormation.match_id.in_(recent_match_ids)
                )
            ).all()
        )
        if formations:
            formation = Counter(formations).most_common(1)[0][0]

    # 2) Oyuncu dakika & ilk 11 alışkanlıkları
    players = {
        p.id: p for p in session.scalars(select(Player).where(Player.current_team_id == team_id)).all()
    }
    recent_starts: Counter[int] = Counter()
    recent_minutes: Counter[int] = Counter()
    season_minutes: Counter[int] = Counter()
    pos_minutes: dict[int, Counter[str]] = defaultdict(Counter)

    if season_match_ids:
        all_stats = session.scalars(
            select(PlayerMatchStat).where(
                PlayerMatchStat.team_id == team_id, PlayerMatchStat.match_id.in_(season_match_ids)
            )
        ).all()
        recent_set = set(recent_match_ids)
        for st in all_stats:
            season_minutes[st.player_id] += st.minutes_played
            pos = st.played_position or (players[st.player_id].primary_position if st.player_id in players else "CM")
            pos_minutes[st.player_id][pos] += st.minutes_played
            if st.match_id in recent_set:
                recent_minutes[st.player_id] += st.minutes_played
                if st.is_starter:
                    recent_starts[st.player_id] += 1

    # Kadroda olmayan ama maçta oynamış oyuncuları da isim için yükle
    missing_player_ids = set(season_minutes.keys()) - set(players.keys())
    if missing_player_ids:
        for p in session.scalars(select(Player).where(Player.id.in_(missing_player_ids))).all():
            players[p.id] = p

    def habitual_position(pid: int) -> str:
        if pos_minutes.get(pid):
            return pos_minutes[pid].most_common(1)[0][0]
        return players[pid].primary_position if pid in players else "CM"

    # 3) Alışılmış ilk 11: 1 GK + 10 saha oyuncusu
    all_pids = list(players.keys())
    gks = sorted(
        [pid for pid in all_pids if habitual_position(pid) == "GK"],
        key=lambda pid: (recent_starts[pid], recent_minutes[pid], season_minutes[pid]),
        reverse=True,
    )
    outfield = sorted(
        [pid for pid in all_pids if habitual_position(pid) != "GK"],
        key=lambda pid: (recent_starts[pid], recent_minutes[pid], season_minutes[pid]),
        reverse=True,
    )
    habitual_xi = gks[:1] + outfield[:10]

    # 4) Güncel sakatlık/ceza durumları
    availability = _latest_availability_map(
        session,
        team_id,
        cutoff,
        lookback_days=settings.availability_lookback_days,
        min_confidence=settings.availability_min_confidence,
    )
    unavailable_ids = {pid for pid, av in availability.items() if av.status in UNAVAILABLE_STATUSES}

    selected_ids: set[int] = set(pid for pid in habitual_xi if pid not in unavailable_ids)
    starters: list[LineupSlot] = []
    missing_list: list[MissingStarter] = []

    def pick_backup(target_pos: str) -> int | None:
        compat = COMPATIBLE_POSITIONS.get(target_pos, (target_pos, "CM"))
        for pos_candidate in compat:
            pool = [
                pid
                for pid in all_pids
                if pid not in selected_ids
                and pid not in unavailable_ids
                and (pos_minutes[pid].get(pos_candidate, 0) > 0 or players[pid].primary_position == pos_candidate)
            ]
            if pool:
                pool.sort(
                    key=lambda pid: (pos_minutes[pid].get(pos_candidate, 0), season_minutes[pid], recent_minutes[pid]),
                    reverse=True,
                )
                return pool[0]
        # Son çare: uygun herhangi bir kadro oyuncusu
        fallback = [pid for pid in all_pids if pid not in selected_ids and pid not in unavailable_ids]
        if fallback:
            fallback.sort(key=lambda pid: (season_minutes[pid], recent_minutes[pid]), reverse=True)
            return fallback[0]
        return None

    for pid in habitual_xi:
        pos = habitual_position(pid)
        name = players[pid].canonical_name
        av = availability.get(pid)

        if pid in unavailable_ids and av is not None:
            backup_id = pick_backup(pos)
            backup_name = players[backup_id].canonical_name if backup_id is not None else None
            missing_list.append(
                MissingStarter(
                    player_id=pid,
                    player_name=name,
                    position=pos,
                    status=av.status,
                    confidence=av.confidence,
                    replacement_id=backup_id,
                    replacement_name=backup_name,
                )
            )
            if backup_id is not None:
                selected_ids.add(backup_id)
                b_av = availability.get(backup_id)
                b_prob = STATUS_PLAY_PROBABILITY.get(b_av.status, 0.90) if b_av else 0.90
                starters.append(
                    LineupSlot(
                        player_id=backup_id,
                        player_name=players[backup_id].canonical_name,
                        position=pos,
                        play_probability=b_prob,
                        status="substituted_in",
                        recent_starts=recent_starts[backup_id],
                        season_minutes=season_minutes[backup_id],
                        replaces_player_id=pid,
                        replaces_player_name=name,
                    )
                )
        else:
            status = av.status if av is not None else AvailabilityStatus.AVAILABLE
            play_prob = STATUS_PLAY_PROBABILITY.get(status, 0.95)
            starters.append(
                LineupSlot(
                    player_id=pid,
                    player_name=name,
                    position=pos,
                    play_probability=play_prob,
                    status=status,
                    recent_starts=recent_starts[pid],
                    season_minutes=season_minutes[pid],
                )
            )

    return EstimatedLineup(
        team_id=team_id,
        cutoff_utc=cutoff,
        formation=formation,
        matches_sampled=len(recent_match_ids),
        starters=starters,
        missing_starters=missing_list,
    )
