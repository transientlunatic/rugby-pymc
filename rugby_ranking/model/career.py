"""Career-stage (ageing) effects for the exact event-level fit.

Dates of birth are not in the data, so age is approximated by *seasons played*: the number of
earlier rugby years (August to July) in which a player appears in any lineup. :class:`CareerModel`
adds three things to :class:`~rugby_ranking.model.exact.ExactModel`, each optional:

* ``curve``: a smooth try-scoring curve in career stage, a Gaussian process (squared
  exponential) over 0, 1, ... ``MAX_STAGE`` seasons, either one for everybody or one each for
  forwards and backs;
* ``drift``: each player's try effect may move from season to season, with the same
  "level plus Ornstein-Uhlenbeck drift" covariance as the team effects;
* ``trend``: a random walk over rugby years in each score type's baseline. Without it a
  league-wide change over time can pass for ageing, since careers in the data lengthen with time.

A player already present in the first year a competition has lineups had probably played before,
so their count is only a lower bound. Those careers are left off the curve and share a
separate constant instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg as sl
import scipy.sparse as sp

from rugby_ranking.model.exact import (HYPER_NAMES, _HYPER_PRIOR, _START, EventData, ExactModel,
                                       _constrain)

MAX_STAGE = 12          # seasons; longer careers share the last point
FORWARDS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 19, 20)


def rugby_year(dates: pd.Series) -> pd.Series:
    """Year in which the August-to-July season holding each date began."""
    when = pd.to_datetime(dates, utc=True)
    return when.dt.year - (when.dt.month < 8).astype(int)


def career_table(appearances: pd.DataFrame, max_gap: int = 6, min_matches: int = 30) -> pd.DataFrame:
    """One row per (player, rugby year) with ``stage`` (earlier years played) and ``censored``.

    ``appearances`` needs ``player_name``, ``date`` and ``competition``, and should hold every
    lineup, not only the matches the model is fitted to. Players are identified by name, so a
    gap of more than ``max_gap`` years is taken to be a namesake and restarts the count.
    A career is censored if it begins in the first year its competition has at least
    ``min_matches`` matches with lineups.
    """
    df = appearances[["player_name", "date", "competition"]].assign(year=rugby_year(appearances["date"]))
    matches = df.drop_duplicates(["competition", "date"]).groupby(["competition", "year"]).size()
    covered = matches[matches >= min_matches].reset_index().groupby("competition")["year"].min()

    first = df.sort_values("date").drop_duplicates(["player_name", "year"])
    first = first.sort_values(["player_name", "year"]).reset_index(drop=True)
    gap = first.groupby("player_name")["year"].diff()
    career = (gap.isna() | (gap > max_gap)).cumsum()
    first["stage"] = first.groupby(career).cumcount()
    start = first["year"].groupby(career).transform("first")
    comp = first["competition"].groupby(career).transform("first")
    first["censored"] = start <= comp.map(covered).fillna(-np.inf)
    return first[["player_name", "year", "stage", "censored"]]


class CareerModel(ExactModel):
    def __init__(self, data: EventData, careers: pd.DataFrame, curve: str | None = "shared",
                 drift: bool = True, trend: bool = True, train: np.ndarray | None = None,
                 fixed: dict[str, float] | None = None):
        """``careers`` comes from :func:`career_table`. Rows where ``train`` is False carry no
        likelihood; the priors carry the effects forward to them, which is how to forecast."""
        if curve not in (None, "shared", "position"):
            raise ValueError("curve must be None, 'shared' or 'position'.")
        rows = data.rows
        train = np.ones(len(rows), bool) if train is None else np.asarray(train, bool)
        counts = data.counts * train
        groups = [(k, ix[train[ix]]) for k, ix in data.groups if train[ix].any()]
        super().__init__(EventData(rows, counts, groups), fixed)
        self.train, self.curve, self.drift, self.trend = train, curve, drift, trend
        self._offset = np.where(train, self._offset, -40.0)   # no expected scores, no influence

        year = rugby_year(rows["date"]).to_numpy()
        info = pd.DataFrame({"player_name": rows["player_name"], "year": year}).merge(
            careers, how="left", on=["player_name", "year"])
        if info["stage"].isna().any():
            raise ValueError("careers does not cover every row.")
        self.row_year = year
        self.stage = np.minimum(info["stage"].to_numpy(int), MAX_STAGE)
        self.censored = info["censored"].to_numpy(bool)
        self.group_of_row = (np.where(rows["position"].isin(FORWARDS), 0, 1) if curve == "position"
                             else np.zeros(len(rows), int))
        self.n_curves = 2 if curve == "position" else 1
        self.years = np.arange(year.min(), year.max() + 1)

        # extra columns of the global block: curve points, censored constants, year trend
        self._n_curve = self.n_curves * (MAX_STAGE + 1) if curve else 0
        self._n_censored = self.n_curves if curve else 0
        self._n_trend = 4 * len(self.years) if trend else 0
        self._G = self._G_base + self._n_curve + self._n_censored + self._n_trend

        if drift:
            key = pd.MultiIndex.from_arrays([self._p, year])
            self._p_try, nodes = pd.factorize(key)
            self.n_try = len(nodes)
            self._node_player = np.array([p for p, _ in nodes])
            self._node_year = np.array([y for _, y in nodes])

        extra = []
        if curve:
            extra += [("sd_curve", (np.log(0.3), 1.0), 0.3), ("ell_curve", (np.log(4.0), 0.7), 4.0)]
        if drift:
            extra += [("f_player", (0.0, 1.5), 0.0), ("ell_player", (np.log(3.0), 1.0), np.log(3.0))]
        if trend:
            extra += [("sd_trend", (np.log(0.05), 1.0), 0.05)]
        self.hyper_names = HYPER_NAMES + tuple(n for n, _, _ in extra)
        self._hyper_prior = np.concatenate([_HYPER_PRIOR, [p for _, p, _ in extra]]) if extra else _HYPER_PRIOR
        start = [v if n.startswith("f_") or n == "ell_player" else np.log(v) for n, _, v in extra]
        self._start = np.concatenate([_START, start])
        self.hyper = {**_constrain(self._start, self.hyper_names), **self.fixed}

    # -- pieces of the model

    def _player_precision(self, h):
        if not self.drift:
            return super()._player_precision(h)
        order = np.lexsort((self._node_year, self._node_player))
        sizes = np.bincount(self._node_player, minlength=self.n_players)
        first = np.r_[0, np.cumsum(sizes)[:-1]]
        R, C, V, logdet = [], [], [], 0.0
        for k in np.unique(sizes):
            ix = order[first[sizes == k][:, None] + np.arange(k)]
            lag = np.abs(self._node_year[ix][:, :, None] - self._node_year[ix][:, None, :])
            cov = (1 - h["f_player"]) * np.exp(-lag / h["ell_player"]) + h["f_player"] + 1e-3 * np.eye(k)
            V.append(np.linalg.inv(cov).ravel())
            R.append(np.repeat(ix, k, axis=1).ravel())
            C.append(np.tile(ix, (1, k)).ravel())
            logdet -= np.linalg.slogdet(cov)[1].sum()
        n = self.n_try
        tries = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, n))
        return sp.block_diag([tries, sp.identity(self.n_players)]).tocsr(), float(logdet)

    def curve_covariance(self, h) -> np.ndarray:
        s = np.arange(MAX_STAGE + 1)
        k = np.exp(-0.5 * ((s[:, None] - s[None, :]) / h["ell_curve"]) ** 2)
        return h["sd_curve"] ** 2 * (k + 1e-4 * np.eye(len(s)))

    def _global_prior(self, h):
        precision, mean, logdet = super()._global_prior(h)
        blocks = [precision]
        if self.curve:
            cov = self.curve_covariance(h)
            blocks += [sp.csr_matrix(sl.inv(cov))] * self.n_curves
            logdet -= self.n_curves * np.linalg.slogdet(cov)[1]
            blocks.append(sp.identity(self._n_censored))            # N(0, 1)
        if self.trend:
            n = len(self.years)
            steps = np.eye(n) - np.eye(n, k=-1)                     # first year ~ N(0, 1)
            scale = np.r_[1.0, np.full(n - 1, h["sd_trend"])]
            walk = (steps.T / scale ** 2) @ steps
            blocks += [sp.csr_matrix(walk)] * 4
            logdet -= 4 * 2 * np.log(scale).sum()
        precision = sp.block_diag(blocks).tocsr()
        return precision, np.r_[mean, np.zeros(self._G - len(mean))], logdet

    def _design(self, h):
        XP, XG = super()._design(h)
        n, r = self.n, np.arange(self.n)
        extra = []
        if self.curve:
            on = ~self.censored
            points = sp.csr_matrix((np.ones(on.sum()), (r[on], (self.group_of_row * (MAX_STAGE + 1) + self.stage)[on])),
                                   shape=(n, self._n_curve))
            const = sp.csr_matrix((np.ones((~on).sum()), (r[~on], self.group_of_row[~on])),
                                  shape=(n, self._n_censored))
            tries = sp.hstack([points, const])
            extra.append(sp.vstack([tries, sp.csr_matrix((3 * n, tries.shape[1]))]))     # tries only
        if self.trend:
            column = self.row_year - self.years[0]
            extra.append(sp.block_diag([sp.csr_matrix((np.ones(n), (r, column)), shape=(n, len(self.years)))] * 4))
        return XP, sp.hstack([XG, *extra]).tocsr()

    # -- outputs

    def curve_draws(self, others: np.ndarray) -> np.ndarray:
        """(n_curves, MAX_STAGE + 1, ...) curve values from global-block values or draws."""
        x = others[..., self._G_base:self._G_base + self._n_curve]
        return x.reshape(*x.shape[:-1], self.n_curves, MAX_STAGE + 1)

    def _exported_effects(self, players, others):
        """Each player's try effect as of their latest training row, including the curve (on the
        scale ``a_try``), and the latest year's trend folded into ``alpha``."""
        h, n_samples = self.hyper, len(players)
        kick = players[:, self.n_try:]
        last = (pd.DataFrame({"p": self._p, "year": self.row_year, "row": np.arange(self.n)})[self.train]
                .sort_values(["p", "year"]).drop_duplicates("p", keep="last"))
        p, row = last["p"].to_numpy(), last["row"].to_numpy()
        tries = np.zeros((n_samples, self.n_players))
        tries[:, p] = players[:, self._p_try[row]]
        if self.curve:
            c = self.curve_draws(others)
            const = others[:, self._G_base + self._n_curve:self._G_base + self._n_curve + self._n_censored]
            value = np.where(self.censored[row], const[:, self.group_of_row[row]],
                             c[:, self.group_of_row[row], self.stage[row]])
            tries[:, p] += value / h["a_try"]
        if self.trend:
            others = others.copy()
            at = self._G_base + self._n_curve + self._n_censored
            walk = others[:, at:at + self._n_trend].reshape(n_samples, 4, len(self.years))
            latest = self.row_year[self.train].max() - self.years[0]
            others[:, 2 * self.n_nodes:2 * self.n_nodes + 4] += walk[:, :, latest]
        return tries, kick, others
