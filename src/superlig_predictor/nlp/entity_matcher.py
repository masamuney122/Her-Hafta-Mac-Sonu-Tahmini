"""Türkçe normalizasyon + takım filtresi + RapidFuzz + alias tablosu ile oyuncu/takım eşleştirici."""

from dataclasses import dataclass

from rapidfuzz import fuzz, process
from sqlalchemy import select
from sqlalchemy.orm import Session

from superlig_predictor.core.config import get_settings
from superlig_predictor.core.text_norm import normalize_name
from superlig_predictor.db.models import Player, PlayerAlias, Team, TeamAlias


@dataclass(frozen=True)
class EntityMatch:
    entity_id: int
    canonical_name: str
    score: float       # 0..100
    method: str        # "exact" | "alias_exact" | "fuzzy"


class EntityMatcher:
    def __init__(self, session: Session, *, threshold: float | None = None) -> None:
        self.session = session
        self.threshold = threshold if threshold is not None else get_settings().entity_match_threshold

    def match_team(self, raw_team_name: str) -> EntityMatch | None:
        norm = normalize_name(raw_team_name)
        if not norm:
            return None

        # 1) Birebir alias eşleşmesi
        alias = self.session.scalars(select(TeamAlias).where(TeamAlias.alias_normalized == norm)).first()
        if alias is not None:
            team = self.session.get(Team, alias.team_id)
            if team is not None:
                return EntityMatch(team.id, team.canonical_name, 100.0, "alias_exact")

        # 2) RapidFuzz yedek eşleşme
        all_aliases = self.session.scalars(select(TeamAlias)).all()
        if not all_aliases:
            return None
        choices = {a.alias_normalized: a.team_id for a in all_aliases}
        best = process.extractOne(norm, list(choices.keys()), scorer=fuzz.WRatio)
        if best is None or best[1] < max(self.threshold, 85.0):
            return None
        team_id = choices[best[0]]
        team = self.session.get(Team, team_id)
        if team is None:
            return None
        return EntityMatch(team.id, team.canonical_name, float(best[1]), "fuzzy")

    def match_player(
        self,
        raw_player_name: str,
        team_id: int,
        *,
        remember_alias: bool = True,
    ) -> EntityMatch | None:
        """Oyuncuyu yalnızca hedef takım (`team_id`) içinde arar."""
        norm = normalize_name(raw_player_name)
        if not norm:
            return None

        players = self.session.scalars(select(Player).where(Player.current_team_id == team_id)).all()
        if not players:
            return None
        player_by_id = {p.id: p for p in players}

        # 1) Oyuncu canonical normalized_name birebir eşleşmesi
        for p in players:
            if p.normalized_name == norm:
                return EntityMatch(p.id, p.canonical_name, 100.0, "exact")

        # 2) player_aliases birebir eşleşmesi (takım filtresiyle)
        aliases = self.session.scalars(
            select(PlayerAlias).where(PlayerAlias.player_id.in_(list(player_by_id.keys())))
        ).all()
        for a in aliases:
            if a.alias_normalized == norm:
                p = player_by_id[a.player_id]
                return EntityMatch(p.id, p.canonical_name, 100.0, "alias_exact")

        # 3) RapidFuzz (canonical + alias adayları üzerinde)
        candidates: dict[str, int] = {p.normalized_name: p.id for p in players}
        for a in aliases:
            candidates.setdefault(a.alias_normalized, a.player_id)

        best = process.extractOne(norm, list(candidates.keys()), scorer=fuzz.WRatio)
        if best is None or best[1] < self.threshold:
            return None

        matched_id = candidates[best[0]]
        matched_player = player_by_id[matched_id]
        if remember_alias:
            self._store_alias(matched_id, raw_player_name, norm, score=float(best[1]))
        return EntityMatch(matched_id, matched_player.canonical_name, float(best[1]), "fuzzy")

    def _store_alias(self, player_id: int, raw: str, norm: str, *, score: float) -> None:
        exists = self.session.scalars(
            select(PlayerAlias).where(PlayerAlias.player_id == player_id, PlayerAlias.alias_normalized == norm)
        ).first()
        if exists is None:
            self.session.add(
                PlayerAlias(
                    player_id=player_id,
                    alias_raw=raw[:120],
                    alias_normalized=norm[:120],
                    source="nlp_fuzzy",
                    confidence=round(score / 100.0, 3),
                )
            )
            self.session.flush()
