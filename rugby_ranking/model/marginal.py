"""Team strengths from tries, conversions and kicks, using matches where only the score is known.

A side's score S is made of t tries, c conversions and k kicked goals (penalties and drop goals)
with 5t + 2c + 3k = S and c <= t. Where the events were recorded, (t, c, k) is data. Where only
the score was recorded it is latent, and the likelihood is the sum over every way of making S:

    p(S) = sum_{(t, c, k)} Poisson(t | lambda_try) Binomial(c | t, kappa) Poisson(k | lambda_kick)

Partial records (say, a match report that omits some kicks) restrict the sum to the
decompositions with at least the recorded number of each. The sum is exact, so NUTS samples the
same posterior it would by treating (t, c, k) as unknowns. Penalty tries count as a try, plus a
conversion where one was added or where they are worth seven points.

This is a team-level model: it says nothing about players.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import gammaln, logsumexp


@lru_cache(maxsize=None)
def decompositions(score: int, min_tries: int = 0, min_conversions: int = 0, min_kicks: int = 0) -> tuple:
    """Every (tries, conversions, kicks) that gives ``score`` with at least the stated numbers."""
    return tuple(
        (t, c, (score - 5 * t - 2 * c) // 3)
        for t in range(min_tries, score // 5 + 1)
        for c in range(min_conversions, t + 1)
        if (rest := score - 5 * t - 2 * c) >= 0 and rest % 3 == 0 and rest // 3 >= min_kicks
    )


def prepare(rows: pd.DataFrame) -> dict:
    """``rows``: one per team per match, with columns team, opponent, season, is_home, score, and
    tries, conversions, kicks (NaN where unknown). Optional min_tries, min_conversions, min_kicks."""
    teams = sorted(set(rows["team"]) | set(rows["opponent"]))
    seasons = sorted(rows["season"].unique())
    ways = []
    for r in rows.to_dict("records"):
        if not pd.isna(r["tries"]):
            found = ((int(r["tries"]), int(r["conversions"]), int(r["kicks"])),)
        else:
            low = [int(np.nan_to_num(r.get(f"min_{k}", 0))) for k in ("tries", "conversions", "kicks")]
            found = decompositions(int(r["score"]), *low)
        if not found:
            raise ValueError(f"no way to make {r['score']} for {r['team']} v {r['opponent']} ({r['season']})")
        ways.append(found)
    width = max(map(len, ways))
    table = np.zeros((len(ways), width, 3))
    valid = np.zeros((len(ways), width), dtype=bool)
    for i, w in enumerate(ways):
        table[i, : len(w)] = w
        valid[i, : len(w)] = True
    ix = {t: i for i, t in enumerate(teams)}
    return dict(
        teams=teams, seasons=seasons, ways=table, valid=valid,
        team=rows["team"].map(ix).to_numpy(), opponent=rows["opponent"].map(ix).to_numpy(),
        season=rows["season"].map({s: i for i, s in enumerate(seasons)}).to_numpy(),
        home=rows["is_home"].to_numpy(dtype=float),
    )


def _terms(data: dict):
    t, c, k = (data["ways"][..., i] for i in range(3))
    log_count = -gammaln(c + 1) - gammaln(np.maximum(t - c, 0) + 1) - gammaln(k + 1)
    return t, c, k, log_count          # the t! of the Poisson cancels that of the binomial


def build(data: dict) -> pm.Model:
    T, S = len(data["teams"]), len(data["seasons"])
    t, c, k, log_count = _terms(data)
    i, o, s, home = data["team"], data["opponent"], data["season"], data["home"]
    with pm.Model() as model:
        mu_try, mu_kick = pm.Normal("mu_try", 0.8, 0.5), pm.Normal("mu_kick", 0.9, 0.5)
        home_try, home_kick = pm.Normal("home_try", 0.2, 0.2), pm.Normal("home_kick", 0.1, 0.2)
        level_sd = pm.HalfNormal("level_sd", 0.35, shape=2)
        walk_sd = pm.HalfNormal("walk_sd", 0.15, shape=2)
        level = pm.Normal("level", 0, 1, shape=(2, T))
        step = pm.Normal("step", 0, 1, shape=(2, T, S - 1))
        walk = pt.concatenate([pt.zeros((2, T, 1)), pt.cumsum(step, axis=-1)], axis=-1)
        strength = pm.Deterministic(
            "strength", level[:, :, None] * level_sd[:, None, None] + walk * walk_sd[:, None, None])
        attack, defence = strength[0], strength[1]
        kick_sd = pm.HalfNormal("kick_sd", 0.2, shape=2)
        kick_for = pm.Normal("kick_for", 0, 1, shape=T) * kick_sd[0]
        kick_against = pm.Normal("kick_against", 0, 1, shape=T) * kick_sd[1]
        conversion = pm.Normal("conversion", 0.8, 0.5)

        log_try = pm.Deterministic("log_try", mu_try + home_try * home + attack[i, s] - defence[o, s])
        log_kick = pm.Deterministic("log_kick", mu_kick + home_kick * home + kick_for[i] + kick_against[o])
        log_p, log_q = -pt.softplus(-conversion), -pt.softplus(conversion)
        logp = (log_count + t * log_try[:, None] - pt.exp(log_try)[:, None]
                + k * log_kick[:, None] - pt.exp(log_kick)[:, None]
                + c * log_p + (t - c) * log_q)
        logp = pt.where(data["valid"], logp, -1e30)
        pm.Potential("events", pm.math.logsumexp(logp, axis=1).sum())
    return model


def fit(data: dict, draws: int = 1000, tune: int = 1000, seed: int = 1, **kwargs):
    with build(data):
        return pm.sample(draws, tune=tune, chains=4, random_seed=seed, progressbar=False, **kwargs)


def try_probabilities(data: dict, log_try, log_kick, conversion) -> np.ndarray:
    """Posterior P(tries = n | the row's feasible decompositions), shape (rows, max tries + 1).

    ``log_try`` and ``log_kick`` are (draws, rows) and ``conversion`` is (draws,). ``data`` may
    come from a different set of rows than the fit, if the rates were computed for those rows."""
    t, c, k, log_count = _terms(data)
    out = np.zeros((len(t), int(t.max()) + 1))
    index = np.arange(len(t))[:, None]
    for lt, lk, conv in zip(log_try, log_kick, conversion):
        logp = (log_count + t * lt[:, None] + k * lk[:, None]
                - c * np.logaddexp(0, -conv) - (t - c) * np.logaddexp(0, conv))
        logp = np.where(data["valid"], logp, -np.inf)
        np.add.at(out, (index, t.astype(int)), np.exp(logp - logsumexp(logp, axis=1, keepdims=True)))
    return out / len(log_try)
