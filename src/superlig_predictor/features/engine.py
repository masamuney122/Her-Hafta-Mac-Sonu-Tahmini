"""Gelişmiş Özellik Mühendisliği Motoru (tamamen point-in-time / veri sızıntısız).

Her maç için yalnızca `kickoff` tarihinden ÖNCEKİ verilerle şu 5 sinyal grubunu üretir:
1. Mevki bazlı oyuncu formu & alışık olmadığı mevki cezası (2026-27)
2. Olasılıksal eksiklik kayıp puanı — Lineup Drop-off (2026-27)
3. Dizilim eşleşmesi (2025-26 + 2026-27, Bayesian smoothing + 3'lü/4'lü arketip) & sapma
4. İlk 11 sinerjisi (birlikte oynama oranı + son 5 maç kadro istikrarı)
5. İç/dış saha dinamik xG/xGA gücü, bitiricilik sapması (goals - xG) ve dinlenme günü
"""

from collections import Counter

import numpy as np
import pandas as pd

from superlig_predictor.core.config import Settings, get_settings
from superlig_predictor.core.enums import AvailabilityStatus
from superlig_predictor.features.context import match_context_features
from superlig_predictor.features.data import LeagueData, history_before
from superlig_predictor.nlp.schemas import STATUS_PLAY_PROBABILITY

UNAVAILABLE = {AvailabilityStatus.INJURED, AvailabilityStatus.SUSPENDED, AvailabilityStatus.EXCLUDED}


def formation_archetype(formation: str | None) -> str:
    """Nadir dizilimlerde seyreklik sorununu azaltmak için 3'lü/4'lü savunma arketipi."""
    if not formation:
        return "unknown"
    first = formation.strip().split("-")[0]
    if first in ("3", "5"):
        return "back3"
    if first == "4":
        return "back4"
    return "other"


def recent_form_results(
    data: LeagueData,
    team_id: int,
    cutoff: pd.Timestamp,
    *,
    season: str | None = None,
    window: int = 5,
) -> list[str]:
    """Takımın `cutoff` öncesi son `window` lig maçının G/B/M sonuçlarını kronolojik döner."""
    league = data.league_matches
    if season:
        league = league[league["season"] == season]
    hist = history_before(league, cutoff)
    team_matches = hist[(hist["home_id"] == team_id) | (hist["away_id"] == team_id)].tail(window)
    results: list[str] = []
    for row in team_matches.itertuples():
        if row.home_id == team_id:
            gf, ga = int(row.home_goals), int(row.away_goals)
        else:
            gf, ga = int(row.away_goals), int(row.home_goals)
        results.append("G" if gf > ga else ("B" if gf == ga else "M"))
    return results


def _player_match_score(df: pd.DataFrame) -> np.ndarray:
    """90 dk başına oyuncu katkı skoru: xG+xA varsa onu, yoksa şut+kilit pas vekilini + reytingi kullanır."""
    mins = np.clip(df["minutes_played"].to_numpy(dtype=float), 1.0, 90.0)
    xg = df["xg"].to_numpy(dtype=float)
    xa = df["xa"].to_numpy(dtype=float)
    shots = np.nan_to_num(df["shots"].to_numpy(dtype=float), nan=0.0)
    kp = np.nan_to_num(df["key_passes"].to_numpy(dtype=float), nan=0.0)
    rating = np.nan_to_num(df["rating"].to_numpy(dtype=float), nan=6.5)

    has_xg = ~(np.isnan(xg) | np.isnan(xa))
    attack_raw = np.where(has_xg, np.nan_to_num(xg) + np.nan_to_num(xa), 0.11 * shots + 0.08 * kp)
    per90 = attack_raw * (90.0 / mins)
    return per90 + 0.15 * (rating - 6.5)


class MatchFeatureBuilder:
    """Verilen `LeagueData` üzerinden her maç için hızlı ve sızıntısız öznitelik sözlüğü üretir."""

    def __init__(self, data: LeagueData, settings: Settings | None = None) -> None:
        self.data = data
        self.settings = settings or get_settings()
        self._league = data.league_matches
        self._primary_pos: dict[int, str] = (
            dict(zip(data.players["player_id"], data.players["primary_position"]))
            if not data.players.empty
            else {}
        )
        # Dizilim eşleşmesi tablosu: 2025-26 + 2026-27 bitmiş maçların ev/deplasman dizilimleri
        self._formation_matches = self._build_formation_history_frame()

    def _build_formation_history_frame(self) -> pd.DataFrame:
        if self.data.formations.empty or self._league.empty:
            return pd.DataFrame()
        home_f = self.data.formations[self.data.formations["side"] == "home"][["match_id", "formation"]].rename(
            columns={"formation": "home_formation"}
        )
        away_f = self.data.formations[self.data.formations["side"] == "away"][["match_id", "formation"]].rename(
            columns={"formation": "away_formation"}
        )
        merged = self._league.merge(home_f, on="match_id", how="inner").merge(away_f, on="match_id", how="inner")
        if merged.empty:
            return merged
        merged["home_arch"] = merged["home_formation"].map(formation_archetype)
        merged["away_arch"] = merged["away_formation"].map(formation_archetype)
        xg_diff = merged["home_xg"] - merged["away_xg"]
        goal_diff = merged["home_goals"] - merged["away_goals"]
        merged["perf_diff"] = np.where(xg_diff.notna(), xg_diff, goal_diff)
        merged["home_win"] = (merged["home_goals"] > merged["away_goals"]).astype(float) + 0.5 * (
            merged["home_goals"] == merged["away_goals"]
        ).astype(float)
        return merged

    # ------------------------------------------------------------------ ana arayüz

    def build_for_match(
        self,
        home_id: int,
        away_id: int,
        kickoff: pd.Timestamp,
        *,
        as_of: pd.Timestamp | None = None,
    ) -> dict[str, float]:
        # `as_of`: haftalık tahmin kesim anı (haftanın ilk maçı). Tarihsel istatistikler
        # kesinlikle `as_of` öncesine kilitlenir; `kickoff` yalnızca fikstür dinlenme günü içindir.
        cutoff = as_of if as_of is not None else kickoff
        features = match_context_features(self.data.matches, home_id, away_id, kickoff)

        # 1) Dinamik iç/dış saha takım gücü, bitiricilik sapması & son 5 maç momentumu
        home_dyn = self._team_dynamic_form(home_id, cutoff, side="home")
        away_dyn = self._team_dynamic_form(away_id, cutoff, side="away")
        features.update(
            home_venue_xg_for=home_dyn["venue_xg_for"],
            home_venue_xg_against=home_dyn["venue_xg_against"],
            away_venue_xg_for=away_dyn["venue_xg_for"],
            away_venue_xg_against=away_dyn["venue_xg_against"],
            home_finishing_delta=home_dyn["finishing_delta"],
            away_finishing_delta=away_dyn["finishing_delta"],
            home_recent5_ppg=home_dyn["recent5_ppg"],
            away_recent5_ppg=away_dyn["recent5_ppg"],
            recent5_ppg_diff=home_dyn["recent5_ppg"] - away_dyn["recent5_ppg"],
            recent5_gd_diff=home_dyn["recent5_gd"] - away_dyn["recent5_gd"],
        )

        # 2) Dizilim eşleşmesi (2025-26 + 2026-27) & ana dizilim sapması
        form_feats = self._formation_matchup_features(home_id, away_id, cutoff)
        features.update(form_feats)

        # 3) Oyuncu formu, alışık olmadığı mevki cezası, olasılıksal Lineup Drop-off ve İlk 11 Sinerjisi
        home_squad = self._squad_and_synergy_features(home_id, cutoff)
        away_squad = self._squad_and_synergy_features(away_id, cutoff)
        features.update(
            home_xi_form=home_squad["xi_form"],
            away_xi_form=away_squad["xi_form"],
            xi_form_diff=home_squad["xi_form"] - away_squad["xi_form"],
            home_out_of_pos_ratio=home_squad["out_of_pos_ratio"],
            away_out_of_pos_ratio=away_squad["out_of_pos_ratio"],
            home_lineup_dropoff=home_squad["lineup_dropoff"],
            away_lineup_dropoff=away_squad["lineup_dropoff"],
            dropoff_diff=home_squad["lineup_dropoff"] - away_squad["lineup_dropoff"],
            home_xi_synergy=home_squad["xi_synergy"],
            away_xi_synergy=away_squad["xi_synergy"],
            home_lineup_stability=home_squad["lineup_stability"],
            away_lineup_stability=away_squad["lineup_stability"],
        )
        return {k: round(float(v), 4) for k, v in features.items()}

    # ------------------------------------------------------------------ 1. Dinamik Takım Gücü

    def _team_dynamic_form(self, team_id: int, kickoff: pd.Timestamp, *, side: str) -> dict[str, float]:
        season_hist = history_before(self._league[self._league["season"] == self.settings.current_season], kickoff)
        league_avg = 1.30
        if season_hist.empty:
            return {
                "venue_xg_for": league_avg,
                "venue_xg_against": league_avg,
                "finishing_delta": 0.0,
                "recent5_ppg": 1.35,
                "recent5_gd": 0.0,
            }

        # İç saha / deplasman ayrı xG / xGA (düşük örneklem için k=3 pseudo-maç ile smoothing)
        if side == "home":
            venue = season_hist[season_hist["home_id"] == team_id].tail(6)
            xg_for = venue["home_xg"].fillna(venue["home_goals"]).to_numpy(dtype=float)
            xg_ag = venue["away_xg"].fillna(venue["away_goals"]).to_numpy(dtype=float)
        else:
            venue = season_hist[season_hist["away_id"] == team_id].tail(6)
            xg_for = venue["away_xg"].fillna(venue["away_goals"]).to_numpy(dtype=float)
            xg_ag = venue["home_xg"].fillna(venue["home_goals"]).to_numpy(dtype=float)

        k_smooth = 3.0
        n = len(xg_for)
        venue_for = (float(xg_for.sum()) + k_smooth * league_avg) / (n + k_smooth)
        venue_ag = (float(xg_ag.sum()) + k_smooth * league_avg) / (n + k_smooth)

        # Bitiricilik sapması (goals - xG) + son 5 maç puan/gol farkı momentumu
        all_team = season_hist[(season_hist["home_id"] == team_id) | (season_hist["away_id"] == team_id)].tail(5)
        deltas = []
        pts = []
        gds = []
        for row in all_team.itertuples():
            if row.home_id == team_id:
                gf, ga = float(row.home_goals), float(row.away_goals)
                if pd.notna(row.home_xg):
                    deltas.append(gf - float(row.home_xg))
            else:
                gf, ga = float(row.away_goals), float(row.home_goals)
                if pd.notna(row.away_xg):
                    deltas.append(gf - float(row.away_xg))
            pts.append(3.0 if gf > ga else (1.0 if gf == ga else 0.0))
            gds.append(gf - ga)

        finishing_delta = float(np.sum(deltas) / (len(deltas) + 4.0)) if deltas else 0.0
        # Hafif smoothing (k=1.5): son 5 maçta 4 mağlubiyet gibi sert düşüşler net görünür
        recent5_ppg = float((np.sum(pts) + 1.5 * 1.35) / (len(pts) + 1.5)) if pts else 1.35
        recent5_gd = float(np.sum(gds) / (len(gds) + 1.5)) if gds else 0.0
        return {
            "venue_xg_for": venue_for,
            "venue_xg_against": venue_ag,
            "finishing_delta": finishing_delta,
            "recent5_ppg": recent5_ppg,
            "recent5_gd": recent5_gd,
        }

    # ------------------------------------------------------------------ 2. Dizilim Eşleşmesi

    def _expected_formation(self, team_id: int, kickoff: pd.Timestamp) -> tuple[str | None, float]:
        if self.data.formations.empty:
            return None, 0.0
        team_f = self.data.formations[
            (self.data.formations["team_id"] == team_id)
            & (self.data.formations["season"] == self.settings.current_season)
            & (self.data.formations["kickoff"] < kickoff)
        ].sort_values("kickoff")
        if team_f.empty:
            return None, 0.0
        recent = team_f.tail(5)["formation"].tolist()
        expected = Counter(recent).most_common(1)[0][0]
        season_counts = Counter(team_f["formation"].tolist())
        main_freq = season_counts[expected] / len(team_f)
        deviation = 1.0 - main_freq
        return expected, float(deviation)

    def _formation_matchup_features(self, home_id: int, away_id: int, kickoff: pd.Timestamp) -> dict[str, float]:
        h_form, h_dev = self._expected_formation(home_id, kickoff)
        a_form, a_dev = self._expected_formation(away_id, kickoff)
        if not h_form or not a_form or self._formation_matches.empty:
            return {
                "formation_matchup_xg_diff": 0.0,
                "formation_matchup_win_rate": 0.55,
                "home_formation_deviation": h_dev,
                "away_formation_deviation": a_dev,
            }

        hist = history_before(self._formation_matches, kickoff)
        if hist.empty:
            return {
                "formation_matchup_xg_diff": 0.0,
                "formation_matchup_win_rate": 0.55,
                "home_formation_deviation": h_dev,
                "away_formation_deviation": a_dev,
            }

        prior_xg = float(hist["perf_diff"].mean())
        prior_win = float(hist["home_win"].mean())
        k = self.settings.formation_prior_strength

        exact = hist[(hist["home_formation"] == h_form) & (hist["away_formation"] == a_form)]
        if len(exact) >= 4:
            sub = exact
        else:
            # Seyrek dizilim çiftlerinde 3'lü/4'lü arketip grubuna düş
            sub = hist[
                (hist["home_arch"] == formation_archetype(h_form))
                & (hist["away_arch"] == formation_archetype(a_form))
            ]

        n = len(sub)
        smoothed_xg = (float(sub["perf_diff"].sum()) + k * prior_xg) / (n + k) if n > 0 else prior_xg
        smoothed_win = (float(sub["home_win"].sum()) + k * prior_win) / (n + k) if n > 0 else prior_win
        return {
            "formation_matchup_xg_diff": smoothed_xg - prior_xg,
            "formation_matchup_win_rate": smoothed_win,
            "home_formation_deviation": h_dev,
            "away_formation_deviation": a_dev,
        }

    # ------------------------------------------------------------------ 3. Oyuncu, Drop-off ve Sinerji

    def _squad_and_synergy_features(self, team_id: int, kickoff: pd.Timestamp) -> dict[str, float]:
        defaults = {
            "xi_form": 0.20,
            "out_of_pos_ratio": 0.0,
            "lineup_dropoff": 0.0,
            "xi_synergy": 0.50,
            "lineup_stability": 0.60,
        }
        if self.data.player_stats.empty:
            return defaults

        team_pms = self.data.player_stats[
            (self.data.player_stats["team_id"] == team_id)
            & (self.data.player_stats["season"] == self.settings.current_season)
            & (self.data.player_stats["kickoff"] < kickoff)
        ]
        if team_pms.empty:
            return defaults

        match_order = team_pms[["match_id", "kickoff"]].drop_duplicates().sort_values("kickoff")
        recent_match_ids = set(match_order.tail(5)["match_id"].tolist())
        recent = team_pms[team_pms["match_id"].isin(recent_match_ids)]

        # Oyuncu bazlı ağırlıklı form (son 5 maçta oynadığı maçlar)
        scores = _player_match_score(team_pms)
        pms_scored = team_pms.assign(_score=scores)
        player_form: dict[int, float] = {}
        player_pos: dict[int, str] = {}
        for pid, grp in pms_scored.groupby("player_id"):
            last5 = grp.sort_values("kickoff").tail(5)
            w = np.linspace(0.6, 1.0, len(last5))
            # Düşük örneklem smoothing (k=2 -> lig ortalama 0.20)
            player_form[int(pid)] = float((np.sum(w * last5["_score"]) + 0.40) / (np.sum(w) + 2.0))
            pos_counts = Counter(last5["played_position"].dropna().tolist())
            player_pos[int(pid)] = pos_counts.most_common(1)[0][0] if pos_counts else self._primary_pos.get(int(pid), "CM")

        # Alışılmış ilk 11 (son 5 maç başlama + dakika)
        starts_map = recent[recent["is_starter"]].groupby("player_id").size().to_dict()
        mins_map = recent.groupby("player_id")["minutes_played"].sum().to_dict()
        season_mins = team_pms.groupby("player_id")["minutes_played"].sum().to_dict()

        all_pids = list(season_mins.keys())
        gks = sorted(
            [pid for pid in all_pids if player_pos.get(pid) == "GK"],
            key=lambda p: (starts_map.get(p, 0), mins_map.get(p, 0), season_mins.get(p, 0)),
            reverse=True,
        )
        outfield = sorted(
            [pid for pid in all_pids if player_pos.get(pid) != "GK"],
            key=lambda p: (starts_map.get(p, 0), mins_map.get(p, 0), season_mins.get(p, 0)),
            reverse=True,
        )
        habitual_xi = gks[:1] + outfield[:10]
        if not habitual_xi:
            return defaults

        # Cutoff öncesi güncel sakatlık/ceza durumu
        avail_map: dict[int, str] = {}
        if not self.data.availability.empty:
            earliest = kickoff - pd.Timedelta(days=self.settings.availability_lookback_days)
            av = self.data.availability[
                (self.data.availability["team_id"] == team_id)
                & (self.data.availability["observed_at"] < kickoff)
                & (self.data.availability["observed_at"] >= earliest)
                & (self.data.availability["confidence"] >= self.settings.availability_min_confidence)
            ].sort_values("observed_at", ascending=False)
            for row in av.itertuples():
                pid = int(row.player_id)
                if pid not in avail_map:
                    avail_map[pid] = row.status

        # Olasılıksal Lineup Drop-off + Tahmini XI
        estimated_xi: list[int] = []
        used = {pid for pid in habitual_xi if avail_map.get(pid) not in UNAVAILABLE}
        dropoff_total = 0.0
        xi_forms: list[float] = []
        out_of_pos = 0

        for pid in habitual_xi:
            pos = player_pos.get(pid, "CM")
            status = avail_map.get(pid, AvailabilityStatus.AVAILABLE)
            play_prob = STATUS_PLAY_PROBABILITY.get(status, 0.95)
            starter_score = player_form.get(pid, 0.20)

            if status in UNAVAILABLE or status == AvailabilityStatus.DOUBTFUL:
                # Aynı mevkide en çok süre alan uygun yedek
                backups = [
                    b for b in all_pids
                    if b not in used and avail_map.get(b) not in UNAVAILABLE and player_pos.get(b) == pos
                ]
                if not backups:
                    backups = [b for b in all_pids if b not in used and avail_map.get(b) not in UNAVAILABLE]
                backups.sort(key=lambda b: season_mins.get(b, 0), reverse=True)
                backup_id = backups[0] if backups else None
                backup_score = player_form.get(backup_id, 0.12) if backup_id is not None else 0.10
                dropoff_total += (1.0 - play_prob) * max(0.0, starter_score - backup_score)

                if status in UNAVAILABLE and backup_id is not None:
                    used.add(backup_id)
                    estimated_xi.append(backup_id)
                    xi_forms.append(backup_score)
                    if self._primary_pos.get(backup_id, pos) != pos:
                        out_of_pos += 1
                    continue

            estimated_xi.append(pid)
            xi_forms.append(starter_score)
            if self._primary_pos.get(pid, pos) != pos:
                out_of_pos += 1

        # İlk 11 Sinerjisi: tahmini ilk 11'in birlikte başlama oranı
        xi_set = set(estimated_xi)
        starters_by_match = [
            set(grp["player_id"].tolist())
            for _, grp in team_pms[team_pms["is_starter"]].groupby("match_id")
        ]
        if starters_by_match and len(xi_set) > 0:
            coplay = float(np.mean([len(xi_set & s) / len(xi_set) for s in starters_by_match]))
        else:
            coplay = 0.50

        # Son 5 maç kadro istikrarı (ardışık ilk 11 Jaccard ortalaması)
        recent_starters = [
            set(team_pms[(team_pms["match_id"] == mid) & (team_pms["is_starter"])]["player_id"].tolist())
            for mid in match_order.tail(5)["match_id"].tolist()
        ]
        overlaps = [
            len(a & b) / max(1, len(a | b))
            for a, b in zip(recent_starters, recent_starters[1:])
            if a and b
        ]
        stability = float(np.mean(overlaps)) if overlaps else 0.60

        return {
            "xi_form": float(np.mean(xi_forms)) if xi_forms else 0.20,
            "out_of_pos_ratio": out_of_pos / max(1, len(estimated_xi)),
            "lineup_dropoff": dropoff_total,
            "xi_synergy": coplay,
            "lineup_stability": stability,
        }
