"""Kicking: who takes the kicks, how often a side kicks at goal, and how often conversions go over.

The event-level model gives every player an independent Poisson rate of kicks, so a lineup with two
past kickers is expected to score both players' kicks (issue #24). Here the pieces are separate:

* **Who kicks.** The goal-kicking duty in a match is shared by a softmax over the lineup of a player
  propensity plus a shirt effect, fitted to the kicks each player took, recent matches weighted more.
* **Conversions** are binomial in the tries scored (penalty tries need no kick), with a success
  probability for each player.
* **Penalty goals** are Poisson per team and match::

      log rate = intercept + home + competition-season trend + team "penalties won" + kicker

  The trend and the team effect are Gaussian processes in time (see ``exact.team_covariance``).
  The trend matters: penalty goals have declined, and without it team effects absorb the decline.
  A term for the opponent's discipline added nothing once the trend was there, so there is none.

Each piece is a log-concave problem solved at its mode; scales are chosen by the Laplace evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from scipy.special import expit, gammaln

from rugby_ranking.model.data import MatchDataset, scorer_candidates
from rugby_ranking.model.exact import decimal_year, extrapolate, team_covariance

# columns of KickingData.kicks
_KICKS = {"conversion": 0, "penalty": 1, "missed conversion": 2, "missed penalty": 3}
PENALTY_GRID = {
    "sd_trend": (0.1, 0.2, 0.35, 0.6), "ell_trend": (2.0, 4.0, 8.0, 16.0),
    "sd_team": (0.05, 0.1, 0.2, 0.3, 0.45), "f": (0.1, 0.3, 0.5, 0.7), "ell": (2.0, 4.0, 8.0, 16.0),
    "sd_kicker": (0.05, 0.1, 0.15, 0.25),
}
# Chosen on matches before February 2022.
DEFAULTS = {"half_life": 1.0, "sd_choice": 1.0, "sd_accuracy": 0.15,
            "sd_trend": 0.35, "ell_trend": 8.0, "sd_team": 0.2, "f": 0.3, "ell": 8.0, "sd_kicker": 0.15}


@dataclass
class KickingData:
    """``rows``: player-matches (``EventData.rows``). ``team_matches``: one row per team and match.
    ``kicks``: (n_rows, 4) kicks credited to one player, by the columns of ``_KICKS``.
    ``ambiguous``: (candidate rows, column) for kicks whose kicker's name fits several players."""

    rows: pd.DataFrame
    team_matches: pd.DataFrame
    kicks: np.ndarray
    ambiguous: list[tuple[np.ndarray, int]]


def build_kicking_data(dataset: MatchDataset, rows: pd.DataFrame) -> KickingData:
    """Kick and score counts for every team-match in ``rows``."""
    events = {}
    for m in dataset.matches:
        events[(m.match_id, m.home_team)] = m.home_scores or []
        events[(m.match_id, m.away_team)] = m.away_scores or []
    rows = rows.reset_index(drop=True)
    kicks, table, ambiguous = np.zeros((len(rows), 4)), [], []
    index = np.zeros(len(rows), dtype=int)
    for j, (key, g) in enumerate(rows.groupby(["match_id", "team"], sort=False)):
        ix, names = g.index.to_numpy(), [str(x) for x in g["player_name"]]
        index[ix] = j
        n = dict.fromkeys(("tries", "penalty_tries", "conversions", "penalties", "drop_goals"), 0)
        for score in events.get(key, []):
            kind = str(score.get("type", "")).lower()
            if "penalty" in kind and "try" in kind:
                n["tries"] += 1
                n["penalty_tries"] += score.get("value", 7) == 7
                continue
            column = {"try": "tries", "conversion": "conversions", "penalty": "penalties",
                      "drop goal": "drop_goals", "drop_goal": "drop_goals"}.get(kind)
            if column:
                n[column] += 1
            if kind not in _KICKS or not score.get("player"):
                continue
            hits = scorer_candidates(names, score["player"])
            if len(hits) == 1:
                kicks[ix[hits[0]], _KICKS[kind]] += 1
            elif hits:
                ambiguous.append((ix[hits], _KICKS[kind]))
        first = g.iloc[0]
        table.append(dict(match_id=key[0], team=key[1], opponent=first["opponent"], season=first["season"],
                          competition=first["competition"], date=first["date"], is_home=bool(first["is_home"]), **n))
    rows = rows.assign(match=index)
    return KickingData(rows, pd.DataFrame(table), kicks, ambiguous)


def _season_year(dates) -> np.ndarray:
    when = pd.to_datetime(pd.Series(dates), utc=True)
    return (when.dt.year + (when.dt.month >= 8)).to_numpy()


def _nodes(keys):
    nodes = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return nodes, np.array([nodes[k] for k in keys])


def _grouped(nodes, times):
    """``(node indices, their times)`` for each team or competition."""
    groups: dict[str, list[int]] = {}
    for (name, _), i in nodes.items():
        groups.setdefault(name, []).append(i)
    return [(np.array(ix), times[ix]) for ix in groups.values()]


class KickingModel:
    def __init__(self, data: KickingData, settings: dict[str, float] | None = None):
        self.data = data
        self.settings = {**DEFAULTS, **(settings or {})}
        rows = data.rows
        self.players = {p: i for i, p in enumerate(rows["player_name"].unique())}
        self.positions = {p: i for i, p in enumerate(sorted(rows["position"].unique()))}

    # -- who kicks

    def _softmax(self, utility, match, n_matches):
        top = np.full(n_matches, -1e30)
        np.maximum.at(top, match, utility)
        e = np.exp(utility - top[match])
        total = np.bincount(match, e, n_matches)
        with np.errstate(divide="ignore"):
            return e / total[match], np.where(total > 0, np.log(np.maximum(total, 1e-300)) + top, 0.0)

    def _fit_choice(self, attempts, weight, sd_position=2.0):
        nP, nQ, M = len(self.players), len(self.positions), len(self.data.team_matches)
        y = attempts * weight[self._match]
        total = np.bincount(self._match, y, M)
        use = np.nonzero(total[self._match] > 0)[0]
        j, p, q, y, offset = self._match[use], self._p[use], self._q[use], y[use], np.log(self._minutes[use] / 80)
        sd, taken = self.settings["sd_choice"], total > 0

        def objective(x):
            u = x[p] + x[nP + q] + offset
            share, log_z = self._softmax(u, j, M)
            value = (-(y @ u) + total[taken] @ log_z[taken]
                     + 0.5 * np.sum((x[:nP] / sd) ** 2) + 0.5 * np.sum((x[nP:] / sd_position) ** 2))
            r = total[j] * share - y
            return value, np.concatenate([np.bincount(p, r, nP) + x[:nP] / sd**2,
                                          np.bincount(q, r, nQ) + x[nP:] / sd_position**2])

        x = minimize(objective, np.zeros(nP + nQ), jac=True, method="L-BFGS-B", options={"maxiter": 600}).x
        return x[:nP], x[nP:]

    def shares(self, lineups: pd.DataFrame, n_matches: int) -> np.ndarray:
        """Expected share of each match's kicks for each lineup row (``match, player_name, position``)."""
        q = lineups["position"].map(self.positions).to_numpy()
        p = lineups["player_name"].map(self.players).fillna(-1).to_numpy(dtype=int)
        utility = (np.where(p >= 0, self.choice[np.maximum(p, 0)], 0.0) + self.shirt[q]
                   + np.log(self.mean_minutes[q] / 80))
        return self._softmax(utility, lineups["match"].to_numpy(), n_matches)[0]

    # -- conversions

    def _fit_accuracy(self, kicks, share, train):
        """Success by player; misses that name nobody go to the match's kickers by share."""
        tm, nP, M = self.data.team_matches, len(self.players), len(self.data.team_matches)
        made, missed = kicks[:, 0], kicks[:, 2]
        attempts = (tm["tries"] - tm["penalty_tries"]).to_numpy(dtype=float)
        unnamed_made = np.maximum(tm["conversions"].to_numpy() - np.bincount(self._match, made, M), 0)
        unnamed_missed = np.maximum(attempts - tm["conversions"].to_numpy()
                                    - np.bincount(self._match, missed, M), 0)
        a = np.bincount(self._p[train], (made + unnamed_made[self._match] * share)[train], nP)
        b = np.bincount(self._p[train], (missed + unnamed_missed[self._match] * share)[train], nP)
        sd = self.settings["sd_accuracy"]
        intercept, effect = np.log(a.sum() / b.sum()), np.zeros(nP)
        for _ in range(50):
            p = expit(intercept + effect)
            effect -= ((a + b) * p - a + effect / sd**2) / ((a + b) * p * (1 - p) + 1 / sd**2)
            p = expit(intercept + effect)
            intercept -= np.sum((a + b) * p - a) / np.sum((a + b) * p * (1 - p))
        p = expit(intercept + effect)
        self.accuracy, self.base_accuracy = p, float(expit(intercept))
        # Laplace posterior sd of each player's effect on the logit scale
        self.accuracy_logit = intercept + effect
        self.accuracy_logit_sd = 1 / np.sqrt((a + b) * p * (1 - p) + 1 / sd**2)

    # -- penalty goals

    def _fit_penalties(self, settings):
        """Posterior mode of the penalty-goal model and its Laplace log evidence."""
        d, n = self._train_matches, len(self._train_matches)
        tm = self.data.team_matches.iloc[d]
        blocks = [sp.csr_matrix(np.column_stack([np.ones(n), tm["is_home"].to_numpy(dtype=float)]))]
        precisions, means, logdet = [sp.diags([1.0, 100.0])], [np.array([0.5, 0.1])], np.log(100.0)

        def gp_block(groups, size, f, ell, sd, column):
            nonlocal logdet
            R, C, V = [], [], []
            for ix, times in groups:
                chol = sl.cholesky(sd**2 * team_covariance(times, f, ell), lower=True)
                R.append(np.repeat(ix, len(ix)))
                C.append(np.tile(ix, len(ix)))
                V.append(sl.cho_solve((chol, True), np.eye(len(ix))).ravel())
                logdet -= 2 * np.log(np.diag(chol)).sum()
            precisions.append(sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                                            shape=(size, size)))
            blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), column)), shape=(n, size)))
            means.append(np.zeros(size))

        gp_block(self._trend_groups, len(self._trend), 0.5, settings["ell_trend"], settings["sd_trend"],
                 self._trend_column[d])
        gp_block(self._team_groups, len(self._teams), settings["f"], settings["ell"], settings["sd_team"],
                 self._team_column[d])
        nP = len(self.players)
        kicker = sp.csr_matrix((self._train_share, (self._match, self._p)),
                               shape=(len(self.data.team_matches), nP))
        blocks.append(kicker[d])
        precisions.append(sp.identity(nP) / settings["sd_kicker"] ** 2)
        means.append(np.zeros(nP))
        logdet -= 2 * nP * np.log(settings["sd_kicker"])

        X, precision, mean = sp.hstack(blocks).tocsr(), sp.block_diag(precisions).tocsc(), np.concatenate(means)
        y = tm["penalties"].to_numpy(dtype=float)

        def objective(x):
            eta = X @ x
            return np.sum(np.exp(np.clip(eta, -30, 20)) - y * eta) + 0.5 * (x - mean) @ (precision @ (x - mean))

        x, value = mean.copy(), objective(mean)
        for _ in range(60):
            rate = np.exp(X @ x)
            gradient = X.T @ (rate - y) + precision @ (x - mean)
            hessian = splu((X.T @ sp.diags(rate) @ X + precision).tocsc(), permc_spec="MMD_AT_PLUS_A",
                           diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            step = -hessian.solve(gradient)
            decrement, t = -gradient @ step, 1.0
            while (new := objective(x + t * step)) > value + 1e-9 and t > 1e-4:
                t /= 2
            x, value = x + t * step, new
            if decrement < 1e-6:
                break
        evidence = -value - gammaln(y + 1).sum() + 0.5 * logdet - 0.5 * np.log(np.abs(hessian.U.diagonal())).sum()
        unit = np.zeros(len(x))
        unit[1] = 1.0                                   # the home coefficient
        self.home_sd = float(np.sqrt(hessian.solve(unit)[1]))
        return float(evidence), x

    # -- fit and predict

    def fit(self, before: pd.Timestamp | str | None = None, tune: bool = False, verbose: bool = False) -> "KickingModel":
        """Fit to matches dated before ``before`` (all if ``None``). ``tune`` chooses the
        penalty-model settings by their Laplace evidence."""
        data, tm = self.data, self.data.team_matches
        rows = data.rows
        self._match = rows["match"].to_numpy()
        self._p = rows["player_name"].map(self.players).to_numpy()
        self._q = rows["position"].map(self.positions).to_numpy()
        self._minutes = rows["minutes_played"].to_numpy(dtype=float)
        when = pd.to_datetime(tm["date"], utc=True)
        if before is None:
            cut = when.max() + pd.Timedelta(days=1)
        else:
            cut = pd.Timestamp(before)
            cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut
        train_matches = (when < cut).to_numpy()
        train = train_matches[self._match]
        nQ = len(self.positions)
        self.mean_minutes = (np.bincount(self._q[train], self._minutes[train], nQ)
                             / np.maximum(np.bincount(self._q[train], minlength=nQ), 1))
        self.mean_minutes = np.where(self.mean_minutes > 0, self.mean_minutes, 40.0)

        # kicks whose kicker is ambiguous are split by what the candidates kick elsewhere
        kicks = data.kicks.copy()
        history = np.bincount(self._p[train], data.kicks[train].sum(axis=1), len(self.players))
        for ix, column in data.ambiguous:
            w = history[self._p[ix]] + 0.1
            kicks[ix, column] += w / w.sum()
        attempts = kicks.sum(axis=1)

        age = (cut - when).dt.days.to_numpy() / 365.25
        weight = np.where(train_matches, 0.5 ** (np.maximum(age, 0) / self.settings["half_life"]), 0.0)
        self.choice, self.shirt = self._fit_choice(attempts, weight)

        # within a match that has been played: the observed kickers, else the predicted shares
        total = np.bincount(self._match, attempts, len(tm))[self._match]
        utility = self.choice[self._p] + self.shirt[self._q] + np.log(self._minutes / 80)
        predicted = self._softmax(utility, self._match, len(tm))[0]
        self._train_share = np.where(total > 0, attempts / np.maximum(total, 1e-9), predicted)
        self._fit_accuracy(kicks, self._train_share, train)

        self._train_matches = np.nonzero(train_matches)[0]
        self.drop_goal_rate = float(tm.loc[train_matches, "drop_goals"].mean())
        self.penalty_try_share = float(tm.loc[train_matches, "penalty_tries"].sum()
                                       / tm.loc[train_matches, "tries"].sum())

        # nodes of the two processes, including unfitted later ones (their posterior is the prior's)
        team_keys = list(zip(tm["team"], tm["season"]))
        self._teams, self._team_column = _nodes(team_keys)
        self._team_times = pd.Series(decimal_year(tm["date"])).groupby(self._team_column).median().to_numpy()
        self._trend, self._trend_column = _nodes(list(zip(tm["competition"], _season_year(tm["date"]))))
        self._trend_times = np.array([year for _, year in self._trend], dtype=float)
        self._team_groups = _grouped(self._teams, self._team_times)
        self._trend_groups = _grouped(self._trend, self._trend_times)

        if tune:
            best = self._fit_penalties(self.settings)[0]
            for _ in range(2):
                for name, values in PENALTY_GRID.items():
                    for value in values:
                        evidence = self._fit_penalties({**self.settings, name: value})[0]
                        if evidence > best:
                            best, self.settings[name] = evidence, value
                if verbose:
                    print(f"evidence {best:.1f} " + " ".join(f"{k}={self.settings[k]}" for k in PENALTY_GRID), flush=True)

        self.evidence, x = self._fit_penalties(self.settings)   # last call, so home_sd is this fit's
        nT, nC = len(self._teams), len(self._trend)
        self.intercept, self.home = x[0], x[1]
        self.trend_effect, self.team_effect = x[2:2 + nC], x[2 + nC:2 + nC + nT]
        self.kicker_effect = x[2 + nC + nT:]
        return self

    def predict(self, matches: pd.DataFrame, lineups: pd.DataFrame) -> pd.DataFrame:
        """Penalty-goal rate and conversion probability for each team and match.

        ``matches`` has ``team, season, competition, date, is_home``; ``lineups`` has ``match``
        (row position in ``matches``), ``player_name`` and ``position``.
        """
        n = len(matches)
        share = self.shares(lineups, n)
        p = lineups["player_name"].map(self.players).fillna(-1).to_numpy(dtype=int)
        j, known, ix = lineups["match"].to_numpy(), p >= 0, np.maximum(p, 0)
        kicker = np.bincount(j, share * np.where(known, self.kicker_effect[ix], 0.0), n)
        accuracy = np.bincount(j, share * np.where(known, self.accuracy[ix], self.base_accuracy), n)

        def process(nodes, times, values, name, key, at, f, ell):
            node = nodes.get((name, key))
            if node is not None:
                return values[node]
            own = np.array([i for (other, _), i in nodes.items() if other == name], dtype=int)
            return extrapolate(times[own], values[own], at, f, ell)

        s = self.settings
        when, year = decimal_year(matches["date"]), _season_year(matches["date"])
        eta = np.array([
            process(self._trend, self._trend_times, self.trend_effect, r.competition, y, float(y), 0.5, s["ell_trend"])
            + process(self._teams, self._team_times, self.team_effect, r.team, r.season, t, s["f"], s["ell"])
            for r, t, y in zip(matches.itertuples(), when, year)])
        eta += self.intercept + self.home * matches["is_home"].to_numpy(dtype=float) + kicker
        return pd.DataFrame({"penalty_rate": np.exp(eta), "conversion_prob": accuracy}, index=matches.index)
