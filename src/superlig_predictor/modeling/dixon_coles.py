"""Zaman ağırlıklı, prior destekli Dixon-Coles modeli.

Model:
    log(lambda_home) = mu + home_adv + attack[home] + defense[away]
    log(lambda_away) = mu            + attack[away] + defense[home]

Neden bu tasarım:
- **Zaman ağırlığı:** Yakın maçlar daha önemli (yarılanma süresi `half_life_days`).
- **xG karışımı:** Hedef = w * xG + (1 - w) * gol. Gol şansa çok bağlı, xG daha
  kararlıdır; ikisini karıştırmak takım gücünü daha doğru ölçer.
- **Prior (sezon başı bilgi):** Her takımın gücü, sezon başı prior'ına doğru
  çekilir (L2 / Gauss prior = MAP tahmini). Sezon başında model prior'a
  güvenir; maç sayısı arttıkça veri baskın gelir. Soğuk başlangıcı çözer.
- **rho:** Dixon-Coles'un düşük skor (0-0, 1-0, 0-1, 1-1) düzeltmesi;
  gerçek gollerden ayrıca tahmin edilir.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from superlig_predictor.features.data import TeamPrior

DEFAULT_MU = float(np.log(1.30))
DEFAULT_HOME_ADV = 0.20
DEFAULT_RHO = -0.05
MIN_MATCHES_FOR_RHO = 50
RHO_BOUNDS = (-0.20, 0.20)


@dataclass
class DixonColesConfig:
    half_life_days: float = 120.0
    xg_weight: float = 0.65
    prior_sd: float = 0.20


@dataclass
class DixonColesModel:
    config: DixonColesConfig = field(default_factory=DixonColesConfig)
    mu: float = DEFAULT_MU
    home_adv: float = DEFAULT_HOME_ADV
    rho: float = DEFAULT_RHO
    attack: dict[int, float] = field(default_factory=dict)
    defense: dict[int, float] = field(default_factory=dict)
    n_matches: int = 0

    # ------------------------------------------------------------------ eğitim

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp, team_ids: list[int],
            priors: dict[int, TeamPrior] | None = None) -> "DixonColesModel":
        """`matches` yalnızca `as_of` öncesi bitmiş lig maçlarını içermelidir."""
        priors = priors or {}
        teams = sorted(set(team_ids) | set(matches["home_id"]) | set(matches["away_id"]))
        index = {team_id: i for i, team_id in enumerate(teams)}
        n = len(teams)

        prior_att = np.array([priors[t].attack if t in priors else 0.0 for t in teams])
        prior_def = np.array([priors[t].defense if t in priors else 0.0 for t in teams])

        home_idx = matches["home_id"].map(index).to_numpy(dtype=int)
        away_idx = matches["away_id"].map(index).to_numpy(dtype=int)
        y_home = self._blended_target(matches, "home")
        y_away = self._blended_target(matches, "away")
        age_days = (as_of - matches["kickoff"]).dt.total_seconds().to_numpy() / 86400
        weights = np.power(0.5, age_days / self.config.half_life_days)
        inv_var = 1.0 / self.config.prior_sd ** 2

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            mu, home_adv = params[0], params[1]
            att, dfn = params[2:2 + n], params[2 + n:]
            eta_h = mu + home_adv + att[home_idx] + dfn[away_idx]
            eta_a = mu + att[away_idx] + dfn[home_idx]
            lam_h, lam_a = np.exp(eta_h), np.exp(eta_a)

            # Ağırlıklı Poisson negatif log-olabilirlik (sabit terimler hariç) + Gauss prior cezaları
            loss = np.sum(weights * (lam_h - y_home * eta_h)) + np.sum(weights * (lam_a - y_away * eta_a))
            loss += 0.5 * inv_var * (np.sum((att - prior_att) ** 2) + np.sum((dfn - prior_def) ** 2))
            loss += 0.5 * ((mu - DEFAULT_MU) ** 2 + (home_adv - DEFAULT_HOME_ADV) ** 2)  # zayıf prior

            r_h, r_a = weights * (lam_h - y_home), weights * (lam_a - y_away)
            grad = np.zeros_like(params)
            grad[0] = r_h.sum() + r_a.sum() + (mu - DEFAULT_MU)
            grad[1] = r_h.sum() + (home_adv - DEFAULT_HOME_ADV)
            g_att, g_def = inv_var * (att - prior_att), inv_var * (dfn - prior_def)
            np.add.at(g_att, home_idx, r_h)
            np.add.at(g_att, away_idx, r_a)
            np.add.at(g_def, away_idx, r_h)
            np.add.at(g_def, home_idx, r_a)
            grad[2:2 + n], grad[2 + n:] = g_att, g_def
            return float(loss), grad

        start = np.concatenate([[DEFAULT_MU, DEFAULT_HOME_ADV], prior_att, prior_def])
        result = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B")
        params = result.x
        self.mu, self.home_adv = float(params[0]), float(params[1])
        self.attack = {t: float(params[2 + index[t]]) for t in teams}
        self.defense = {t: float(params[2 + n + index[t]]) for t in teams}
        self.n_matches = len(matches)
        self.rho = self._fit_rho(matches, weights)
        return self

    def _blended_target(self, matches: pd.DataFrame, side: str) -> np.ndarray:
        goals = matches[f"{side}_goals"].to_numpy(dtype=float)
        xg = matches[f"{side}_xg"].to_numpy(dtype=float)
        w = self.config.xg_weight
        return np.where(np.isnan(xg), goals, w * xg + (1 - w) * goals)

    def _fit_rho(self, matches: pd.DataFrame, weights: np.ndarray) -> float:
        if len(matches) < MIN_MATCHES_FOR_RHO:
            return DEFAULT_RHO
        lam_h, lam_a = zip(*(self.expected_goals(h, a) for h, a in zip(matches["home_id"], matches["away_id"])))
        lam_h, lam_a = np.array(lam_h), np.array(lam_a)
        goals_h = matches["home_goals"].to_numpy(dtype=int)
        goals_a = matches["away_goals"].to_numpy(dtype=int)

        def neg_log_tau(rho: float) -> float:
            tau = _tau(goals_h, goals_a, lam_h, lam_a, rho)
            return float(-np.sum(weights * np.log(np.clip(tau, 1e-10, None))))

        return float(minimize_scalar(neg_log_tau, bounds=RHO_BOUNDS, method="bounded").x)

    # ------------------------------------------------------------------ tahmin

    def expected_goals(self, home_id: int, away_id: int) -> tuple[float, float]:
        lam_h = np.exp(self.mu + self.home_adv + self.attack.get(home_id, 0.0) + self.defense.get(away_id, 0.0))
        lam_a = np.exp(self.mu + self.attack.get(away_id, 0.0) + self.defense.get(home_id, 0.0))
        return float(lam_h), float(lam_a)


def _tau(goals_h, goals_a, lam_h, lam_a, rho):
    """Dixon-Coles düşük skor düzeltme çarpanı."""
    goals_h, goals_a = np.asarray(goals_h), np.asarray(goals_a)
    tau = np.ones(np.broadcast(goals_h, goals_a, lam_h, lam_a).shape)
    tau = np.where((goals_h == 0) & (goals_a == 0), 1 - lam_h * lam_a * rho, tau)
    tau = np.where((goals_h == 0) & (goals_a == 1), 1 + lam_h * rho, tau)
    tau = np.where((goals_h == 1) & (goals_a == 0), 1 + lam_a * rho, tau)
    tau = np.where((goals_h == 1) & (goals_a == 1), 1 - rho, tau)
    return tau


def score_matrix(lambda_home: float, lambda_away: float, rho: float, max_goals: int = 10) -> np.ndarray:
    """matrix[i, j] = P(ev sahibi i gol, deplasman j gol). Toplamı 1'e normalize edilir."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, lambda_home), poisson.pmf(goals, lambda_away))
    matrix *= _tau(goals[:, None], goals[None, :], lambda_home, lambda_away, rho)
    matrix = np.clip(matrix, 0, None)
    return matrix / matrix.sum()
