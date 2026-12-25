"""Exact (Newton + Laplace) fitting of the event-level model, with a time-correlated team prior.

The model is the joint model of ``RugbyModel.build_joint`` with defence and a separate kicking
effect. Once the loadings (effect scales) are fixed it is a Poisson regression with Gaussian
priors, whose log posterior is concave, so the mode is found by Newton's method instead of ADVI.
The Hessian block for the players is diagonal, leaving a dense Schur complement of only a few
thousand team and position parameters. The posterior is approximated by the Gaussian at the mode,
and the loadings and the team-prior parameters are chosen by maximising the Laplace marginal
likelihood (with weak priors on them).

Two other differences from the ADVI route:

* **Team prior.** Each team-season effect is a club level plus an Ornstein-Uhlenbeck drift in
  calendar time, ``Cov = f + (1 - f) exp(-|t - t'| / ell)`` (unit variance; the loadings carry
  the scale), separately for attack and defence.
* **Every match with complete events is used.** A score whose scorer's name fits several players
  (or none, or a penalty try) is not thrown away: its likelihood is Poisson in the sum of the
  candidates' rates, maximised by EM.

The team effect on penalties and drop goals is held at (effectively) zero. There is one
team-season attack effect shared by all score types, so if those loadings are free the posterior
has a second solution in which that effect describes a side's appetite for kicking and hardly
loads on tries. NUTS finds both. Giving kicks their own team effect is left for later work.

``ExactModel.sample`` returns an ``InferenceData`` with the same variable names as the ADVI fit,
so ``MatchPredictor`` and ``compute_team_rankings`` work unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.special import gammaln

from rugby_ranking.model.core import ModelConfig, RugbyModel
from rugby_ranking.model.data import _SCORE_TYPES, MatchDataset, scorer_candidates

SCORE_TYPES = ("tries", "penalties", "conversions", "drop_goals")
POINTS = (5, 3, 2, 3)


# ── Data ──────────────────────────────────────────────────────────────────────────────────────


@dataclass
class EventData:
    """``rows``: one per player-match. ``counts``: (4, n) scores credited to a single player.
    ``groups``: ``(score type index, row indices)`` for scores that several rows could have made."""

    rows: pd.DataFrame
    counts: np.ndarray
    groups: list[tuple[int, np.ndarray]]


def _event_kind(score: dict) -> tuple[int | None, bool]:
    kind = str(score.get("type", "")).lower()
    if "penalty" in kind and "try" in kind:
        return 0, True
    name = _SCORE_TYPES.get(kind)
    return (None if name is None else SCORE_TYPES.index(name)), False


def build_event_data(dataset: MatchDataset, start_year: int = 2011, min_recorded: float = 0.9,
                     competitions: list[str] | None = None) -> EventData:
    """Rows and score counts for every team-match whose recorded events reach ``min_recorded``
    of its score (including sides that did not score, in matches that have events)."""
    df = dataset.to_dataframe(played_only=True)
    year = pd.to_numeric(df["season"].astype(str).str[:4], errors="coerce")
    df = df[(df["minutes_played"] > 0) & df["position"].between(1, 23) & (year >= start_year)]
    if competitions:
        df = df[df["competition"].isin(competitions)]
    events = {}
    for m in dataset.matches:
        events[(m.match_id, m.home_team)] = m.home_scores or []
        events[(m.match_id, m.away_team)] = m.away_scores or []
    with_events = {match_id for (match_id, _), v in events.items() if v}

    frames, counts, groups, n = [], [], [], 0
    for key, g in df.groupby(["match_id", "team"], sort=False):
        if key[0] not in with_events:
            continue
        parsed, points = [], 0
        for score in events.get(key, []):
            kind, penalty_try = _event_kind(score)
            if kind is None:
                continue
            points += score.get("value") or (7 if penalty_try else POINTS[kind])
            parsed.append((kind, "" if penalty_try else str(score.get("player") or "").strip()))
        if points < min_recorded * g["team_score"].iloc[0]:
            continue
        names = [str(x) for x in g["player_name"]]
        y = np.zeros((4, len(g)))
        for kind, who in parsed:
            hits = scorer_candidates(names, who) if who else []
            if len(hits) == 1:
                y[kind, hits[0]] += 1
            else:
                groups.append((kind, n + np.array(hits if hits else range(len(g)))))
        frames.append(g)
        counts.append(y)
        n += len(g)
    if not frames:
        raise ValueError("No team-matches with complete scoring events.")
    return EventData(pd.concat(frames).reset_index(drop=True), np.concatenate(counts, axis=1), groups)


# ── Priors ────────────────────────────────────────────────────────────────────────────────────


def team_covariance(times: np.ndarray, f: float, ell: float) -> np.ndarray:
    """Unit-variance club level (share ``f``) plus Ornstein-Uhlenbeck drift with time scale ``ell`` years."""
    lag = np.abs(times[:, None] - times[None, :])
    jitter = 1e-3 * np.eye(len(times))       # a team can have two season labels at one time
    return (1 - f) * np.exp(-lag / ell) + f + jitter


def extrapolate(times: np.ndarray, values: np.ndarray, at: float, f: float, ell: float) -> float:
    """Prior conditional mean of a team effect at time ``at`` given its fitted values at ``times``."""
    if len(times) == 0:
        return 0.0
    cross = (1 - f) * np.exp(-np.abs(times - at) / ell) + f
    return float(cross @ np.linalg.solve(team_covariance(times, f, ell), values))


def decimal_year(dates) -> np.ndarray:
    when = pd.to_datetime(pd.Series(dates), utc=True)
    return (when.dt.year + (when.dt.day_of_year - 1) / 365.25).to_numpy()


def season_times(rows: pd.DataFrame, nodes: list[tuple[str, str]]) -> np.ndarray:
    """Decimal year of each (team, season): the median date of its matches."""
    when = pd.to_datetime(rows["date"], utc=True)
    decimal = when.dt.year + (when.dt.day_of_year - 1) / 365.25
    own = decimal.groupby([rows["team"], rows["season"]]).median().to_dict()

    def fallback(season):
        years = [int(y) for y in re.findall(r"\d{4}", str(season))]
        return years[0] + (1.0 if len(years) > 1 else 0.5) if years else float(decimal.median())

    return np.array([own.get(k, fallback(k[1])) for k in nodes], dtype=float)


HYPER_NAMES = ("c_tries", "c_penalties", "c_conversions", "c_drop_goals", "c_defense",
               "a_try", "a_penalties", "a_conversions", "a_drop_goals",
               "f_attack", "ell_attack", "f_defense", "ell_defense")
# (mean, sd) of the weak Gaussian prior on each, in the unconstrained space: log, or logit for f.
_HYPER_PRIOR = np.array([(np.log(0.3), 1.5)] * 9 + [(0.0, 1.5), (np.log(3.0), 1.5)] * 2)
_START = np.log([0.3, 0.05, 0.6, 0.05, 0.35, 0.4, 3.0, 2.5, 2.0])
_START = np.concatenate([_START, [0.0, np.log(4.0), 0.5, np.log(4.0)]])


# Team loadings held at effectively zero (see the module docstring).
FIXED = {"c_penalties": 1e-3, "c_drop_goals": 1e-3}
# prior sd of a competition's departure from the pooled home advantage (log rate)
HOME_COMP_SD = 0.15


def _constrain(theta: np.ndarray, names: tuple[str, ...] = HYPER_NAMES) -> dict[str, float]:
    out = {}
    for name, value in zip(names, theta):
        out[name] = float(1 / (1 + np.exp(-value)) if name.startswith("f_") else np.exp(value))
    return out


def _unconstrain(hyper: dict[str, float], names: tuple[str, ...] = HYPER_NAMES) -> np.ndarray:
    return np.array([np.log(hyper[n] / (1 - hyper[n])) if n.startswith("f_") else np.log(hyper[n])
                     for n in names])


# ── Fit ───────────────────────────────────────────────────────────────────────────────────────


class PlayerBlock:
    """Inverse of the player block of the Hessian: the player prior precision plus the diagonal
    data term. The prior only links entries belonging to one player, so the block is block-diagonal
    and is inverted in batches of equal size."""

    def __init__(self, precision: sp.csr_matrix):
        self.size = precision.shape[0]
        _, label = sp.csgraph.connected_components(precision, directed=False)
        order = np.argsort(label, kind="stable")
        sizes = np.bincount(label)
        first = np.r_[0, np.cumsum(sizes)[:-1]]
        self.members = [order[first[sizes == k][:, None] + np.arange(k)] for k in np.unique(sizes)]
        self.prior = [np.asarray(precision[np.repeat(ix, ix.shape[1], axis=1).ravel(),
                                           np.tile(ix, (1, ix.shape[1])).ravel()]
                                 ).reshape(len(ix), ix.shape[1], ix.shape[1]) for ix in self.members]

    def _assemble(self, blocks) -> sp.csr_matrix:
        R = np.concatenate([np.repeat(ix, ix.shape[1], axis=1).ravel() for ix in self.members])
        C = np.concatenate([np.tile(ix, (1, ix.shape[1])).ravel() for ix in self.members])
        return sp.csr_matrix((np.concatenate([b.ravel() for b in blocks]), (R, C)), shape=(self.size, self.size))

    def invert(self, data_diag: np.ndarray) -> tuple[sp.csr_matrix, float, sp.csr_matrix]:
        """``(inverse, log-determinant, L)`` of prior + diag(data_diag), with ``L L' = inverse``."""
        inverse, root, logdet = [], [], 0.0
        for ix, prior in zip(self.members, self.prior):
            k = ix.shape[1]
            H = prior.copy()
            H[:, np.arange(k), np.arange(k)] += data_diag[ix]
            chol = np.linalg.cholesky(H)
            logdet += 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum()
            li = np.linalg.inv(chol)                      # H^-1 = L^-T L^-1
            root.append(li.transpose(0, 2, 1))
            inverse.append(root[-1] @ li)
        return self._assemble(inverse), float(logdet), self._assemble(root)


@dataclass
class Mode:
    players: np.ndarray            # (2 * n_players): try effects then kicking effects, unit prior
    others: np.ndarray             # attack, defence, alpha, theta, pooled eta, competition eta
    evidence: float                # Laplace log marginal likelihood (complete-data curvature)
    log_likelihood: float
    player_inverse: sp.csr_matrix  # inverse of the player block of the Hessian
    player_root: sp.csr_matrix     # L with L L' = player_inverse
    cross: sp.csr_matrix           # Hessian block players x others
    schur: tuple                   # Cholesky factor of the Schur complement


class ExactModel:
    def __init__(self, data: EventData, fixed: dict[str, float] | None = None):
        """``fixed`` holds hyperparameters at given values (default: ``FIXED``; ``{}`` frees all)."""
        self.data = data
        self.fixed = dict(FIXED if fixed is None else fixed)
        rows = data.rows
        nodes = sorted(set(zip(rows["team"], rows["season"])) | set(zip(rows["opponent"], rows["season"])))
        self.team_seasons = {k: i for i, k in enumerate(nodes)}
        self.times = season_times(rows, nodes)
        by_team: dict[str, list[int]] = {}
        for (team, _), i in self.team_seasons.items():
            by_team.setdefault(team, []).append(i)
        self._by_team = [np.array(v) for v in by_team.values()]

        self.players = {p: i for i, p in enumerate(rows["player_name"].unique())}
        self.positions = {p: i for i, p in enumerate(sorted(rows["position"].unique()))}
        self._p = rows["player_name"].map(self.players).to_numpy()
        self._t = np.array([self.team_seasons[k] for k in zip(rows["team"], rows["season"])])
        self._o = np.array([self.team_seasons[k] for k in zip(rows["opponent"], rows["season"])])
        self._q = rows["position"].map(self.positions).to_numpy()
        self._home = rows["is_home"].to_numpy(dtype=float)
        self._offset = np.log(rows["minutes_played"].to_numpy(dtype=float) / 80.0)

        self.n, self.n_players = len(rows), len(self.players)
        self.n_nodes, self.n_positions = len(nodes), len(self.positions)
        # home block: pooled advantage (4), then each competition's departure from it
        self.competitions = {c: i for i, c in enumerate(sorted(rows["competition"].unique()))}
        self._comp = rows["competition"].map(self.competitions).to_numpy()
        self._home_at = 2 * self.n_nodes + 4 + 4 * self.n_positions
        self._G_base = self._G = self._home_at + 4 + 4 * len(self.competitions)
        # player effects: tries first, then kicks. A subclass may index try effects more finely.
        self._p_try, self.n_try = self._p, self.n_players
        self.hyper_names, self._hyper_prior, self._start = HYPER_NAMES, _HYPER_PRIOR, _START

        g = data.groups
        self._group_type = np.array([k for k, _ in g], dtype=int)
        self._member_row = np.concatenate([ix for _, ix in g]) if g else np.zeros(0, dtype=int)
        self._member_group = np.repeat(np.arange(len(g)), [len(ix) for _, ix in g])

        self.hyper: dict[str, float] = {**self._constrain(_START), **self.fixed}
        self.mode: Mode | None = None

    # -- pieces of the model

    def _team_precision(self, f: float, ell: float):
        R, C, V, logdet = [], [], [], 0.0
        for ix in self._by_team:
            chol = sl.cholesky(team_covariance(self.times[ix], f, ell), lower=True)
            R.append(np.repeat(ix, len(ix)))
            C.append(np.tile(ix, len(ix)))
            V.append(sl.cho_solve((chol, True), np.eye(len(ix))).ravel())
            logdet -= 2 * np.log(np.diag(chol)).sum()
        precision = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                                  shape=(self.n_nodes, self.n_nodes))
        return precision, logdet

    def _constrain(self, theta: np.ndarray) -> dict[str, float]:
        return _constrain(theta, self.hyper_names)

    def _player_precision(self, h: dict[str, float]) -> tuple[sp.csr_matrix, float]:
        """Prior precision of the player effects and its log-determinant."""
        return sp.identity(self.n_try + self.n_players, format="csr"), 0.0

    def _global_prior(self, h: dict[str, float]) -> tuple[sp.csr_matrix, np.ndarray, float]:
        """``(precision, mean, log-determinant)`` of the prior on everything but the players."""
        nT, nQ = self.n_nodes, self.n_positions
        Pa, logdet_a = self._team_precision(h["f_attack"], h["ell_attack"])
        Pd, logdet_d = self._team_precision(h["f_defense"], h["ell_defense"])
        nC, H = len(self.competitions), self._home_at
        precision = sp.block_diag([Pa, Pd, sp.identity(4), sp.identity(4 * nQ) * 4.0, sp.identity(4) * 100.0,
                                   sp.identity(4 * nC) / HOME_COMP_SD**2]).tocsr()
        mean = np.zeros(self._G_base)
        mean[2 * nT:2 * nT + 4] = -2.0                      # alpha ~ N(-2, 1)
        mean[H:H + 4] = 0.1                                 # pooled eta_home ~ N(0.1, 0.1)
        logdet = logdet_a + logdet_d + 4 * nQ * np.log(4.0) + 4 * np.log(100.0) - 8 * nC * np.log(HOME_COMP_SD)
        return precision, mean, logdet

    def _design(self, h: dict[str, float]):
        n, nT, nQ, nP = self.n, self.n_nodes, self.n_positions, self.n_players
        r = np.arange(n)
        a = [h["a_try"], h["a_penalties"], h["a_conversions"], h["a_drop_goals"]]
        c = [h[f"c_{s}"] for s in SCORE_TYPES]
        XP = sp.csr_matrix((np.repeat(a, n),
                            (np.concatenate([s * n + r for s in range(4)]),
                             np.concatenate([self._p_try if s == 0 else self._p + self.n_try for s in range(4)]))),
                           shape=(4 * n, self.n_try + nP))
        R, C, V = [], [], []

        def add(s, column, value):
            R.append(s * n + r)
            C.append(np.broadcast_to(column, (n,)))
            V.append(np.broadcast_to(value, (n,)).astype(float))

        for s in range(4):
            add(s, self._t, c[s])
            if s == 0:                                      # defence acts on tries only
                add(s, nT + self._o, -h["c_defense"])
            add(s, 2 * nT + s, 1.0)
            add(s, 2 * nT + 4 + s * nQ + self._q, 1.0)
            add(s, self._home_at + s, self._home)
            add(s, self._home_at + 4 + s * len(self.competitions) + self._comp, self._home)
        XG = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(4 * n, self._G_base))
        return XP, XG

    def find_mode(self, hyper: dict[str, float] | None = None, start: Mode | None = None,
                  em_steps: int = 8, tol: float = 1e-4) -> Mode:
        """Posterior mode for fixed hyperparameters (EM over shared scores, Newton inside)."""
        h = hyper or self.hyper
        n, nT, G = self.n, self.n_nodes, self._G
        nP = self.n_try + self.n_players
        XP, XG = self._design(h)
        PG, mean, logdet_global = self._global_prior(h)
        PP, logdet_player = self._player_precision(h)
        player_block = PlayerBlock(PP)
        offset = np.tile(self._offset, 4)
        observed = self.data.counts.ravel()
        member = self._group_type[self._member_group] * n + self._member_row
        group, n_groups = self._member_group, len(self._group_type)

        if start is None:
            xP, xG = np.zeros(nP), mean.copy()
            total = self.data.counts.sum(axis=1) + np.bincount(self._group_type, minlength=4) + 1
            xG[2 * nT:2 * nT + 4] = np.log(total / np.exp(self._offset).sum())
        else:
            xP, xG = start.players.copy(), start.others.copy()

        def rate(xP, xG):
            return np.exp(np.clip(offset + XP @ xP + XG @ xG, -50, 30))

        for step in range(em_steps):
            lam = rate(xP, xG)                              # E step: share out ambiguous scores
            shared = np.bincount(group, lam[member], n_groups)
            y = observed + np.bincount(member, lam[member] / shared[group], 4 * n)

            def objective(xP, xG):
                eta = offset + XP @ xP + XG @ xG
                return (np.sum(np.exp(np.clip(eta, -50, 30)) - y * eta)
                        + 0.5 * xP @ (PP @ xP) + 0.5 * (xG - mean) @ (PG @ (xG - mean)))

            value, before = objective(xP, xG), xG.copy()
            for _ in range(60):
                mu = rate(xP, xG)
                gP = XP.T @ (mu - y) + PP @ xP
                gG = XG.T @ (mu - y) + PG @ (xG - mean)
                W = sp.diags(mu)
                inverse, logdet_block, root = player_block.invert(XP.multiply(XP).T @ mu)
                cross = (XP.T @ W @ XG).tocsr()
                BtDi = cross.T @ inverse
                schur = sl.cho_factor((XG.T @ W @ XG + PG).toarray() - (BtDi @ cross).toarray(),
                                      overwrite_a=True)
                dG = -sl.cho_solve(schur, gG - BtDi @ gP)
                dP = -(inverse @ (gP + cross @ dG))
                decrement, t = -(gP @ dP + gG @ dG), 1.0
                while (new := objective(xP + t * dP, xG + t * dG)) > value + 1e-9 and t > 1e-4:
                    t /= 2
                xP, xG, value = xP + t * dP, xG + t * dG, new
                if decrement < tol:
                    break
            if step and np.abs(xG - before).max() < 5e-3:
                break

        lam = rate(xP, xG)
        shared = np.bincount(group, lam[member], n_groups)
        loglik = float(np.sum(observed * np.log(lam) - gammaln(observed + 1)) - lam.sum() + np.log(shared).sum())
        logdet_hessian = logdet_block + 2 * np.log(np.diag(schur[0])).sum()
        logdet_prior = logdet_global + logdet_player
        quad = xP @ (PP @ xP) + (xG - mean) @ (PG @ (xG - mean))
        evidence = float(loglik - 0.5 * quad + 0.5 * logdet_prior - 0.5 * logdet_hessian)
        return Mode(xP, xG, evidence, loglik, inverse, root, cross, schur)

    def fit(self, hyper: dict[str, float] | None = None, optimise: bool = True, max_sweeps: int = 12,
            verbose: bool = False) -> "ExactModel":
        """Choose the hyperparameters (coordinate search on the Laplace evidence) and find the mode."""
        theta = _unconstrain({**self.hyper, **(hyper or {}), **self.fixed}, self.hyper_names)
        free = [i for i, name in enumerate(self.hyper_names) if name not in self.fixed]
        _constrain_ = self._constrain
        mode = self.find_mode(_constrain_(theta))
        if optimise:
            def posterior(th, start):
                m = self.find_mode(_constrain_(th), start=start, em_steps=2)
                penalty = 0.5 * np.sum(((th - self._hyper_prior[:, 0]) / self._hyper_prior[:, 1]) ** 2)
                return m.evidence - penalty, m

            best, mode = posterior(theta, mode)
            step = np.full(len(theta), 0.5)
            for sweep in range(max_sweeps):
                for i in free:
                    if step[i] < 0.06:
                        continue
                    trials = {0.0: (best, mode)}
                    for sign in (1, -1):
                        move = sign * step[i]
                        trial = theta.copy()
                        trial[i] += move
                        trials[move] = posterior(trial, mode)
                        if trials[move][0] > best + 2:
                            break
                    if len(trials) == 3:                    # parabola through the three points
                        h = step[i]
                        lo, mid, hi = trials[-h][0], trials[0.0][0], trials[h][0]
                        if lo - 2 * mid + hi < 0:
                            move = float(np.clip(0.5 * h * (lo - hi) / (lo - 2 * mid + hi), -2 * h, 2 * h))
                            if abs(move) > 0.03:
                                trial = theta.copy()
                                trial[i] += move
                                trials[move] = posterior(trial, mode)
                    move = max(trials, key=lambda k: trials[k][0])
                    if trials[move][0] > best + 0.3:
                        theta[i] += move
                        best, mode = trials[move]
                        step[i] = min(max(abs(move), 0.12), 1.0)
                    else:
                        step[i] /= 2.5
                if verbose:
                    print(f"sweep {sweep}: log posterior {best:.1f} "
                          + " ".join(f"{k}={v:.3g}" for k, v in _constrain_(theta).items()), flush=True)
                if step[free].max() < 0.06:
                    break
            mode = self.find_mode(_constrain_(theta), start=mode)
        self.hyper, self.mode = _constrain_(theta), mode
        return self

    # -- outputs

    def predict_rates(self, matches: pd.DataFrame, lineups: pd.DataFrame) -> np.ndarray:
        """Expected scores of each type, ``(n_matches, 4)``, at the posterior mode.

        ``matches`` has one row per team and match (``team, opponent, season, date, is_home``);
        ``lineups`` has ``match`` (row position in ``matches``), ``player_name`` and ``position``.
        Unlike ``MatchPredictor``, an unseen team-season is extrapolated with the team prior, and a
        player with no fitted data gets the average multiplier for the position. Minutes are the
        training average for the position, since they are not known before a match.
        """
        if self.mode is None:
            raise ValueError("Call fit() first.")
        m, h, nT, nQ, nP = self.mode, self.hyper, self.n_nodes, self.n_positions, self.n_players
        tries, kicks, others = (x[0] for x in self._exported_effects(m.players[None], m.others[None]))
        alpha = others[2 * nT:2 * nT + 4]
        theta = others[2 * nT + 4:self._home_at].reshape(4, nQ)
        home = self._home_advantage(others)
        comp = (matches["competition"].map(self.competitions).fillna(-1).to_numpy(dtype=int)
                if "competition" in matches else np.full(len(matches), -1))
        teams: dict[str, list[int]] = {}
        for (team, _), i in self.team_seasons.items():
            teams.setdefault(team, []).append(i)

        def effect(team, season, at, offset, kind):
            node = self.team_seasons.get((team, season))
            if node is not None:
                return others[offset + node]
            ix = np.array(teams.get(team, []), dtype=int)
            return extrapolate(self.times[ix], others[offset + ix], at, h[f"f_{kind}"], h[f"ell_{kind}"])

        when = decimal_year(matches["date"])
        attack = np.array([effect(r.team, r.season, t, 0, "attack") for r, t in zip(matches.itertuples(), when)])
        defence = np.array([effect(r.opponent, r.season, t, nT, "defense")
                            for r, t in zip(matches.itertuples(), when)])

        minutes = np.exp(self._offset) * 80
        mean_minutes = (np.bincount(self._q, minutes, nQ) / np.bincount(self._q, minlength=nQ))
        j = lineups["match"].to_numpy()
        q = lineups["position"].map(self.positions).to_numpy()
        p = lineups["player_name"].map(self.players).fillna(-1).to_numpy(dtype=int)
        at_home = matches["is_home"].to_numpy(dtype=float)
        a = [h["a_try"], h["a_penalties"], h["a_conversions"], h["a_drop_goals"]]
        out = np.zeros((len(matches), 4))
        for s, score_type in enumerate(SCORE_TYPES):
            x = tries if s == 0 else kicks
            weight = np.exp(self._offset + theta[s][self._q])
            average = (np.bincount(self._q, weight * np.exp(a[s] * x[self._p]), nQ)
                       / np.bincount(self._q, weight, nQ))
            multiplier = np.where(p >= 0, np.exp(a[s] * x[np.maximum(p, 0)]), average[q])
            eta = alpha[s] + home[s][comp] * at_home + h[f"c_{score_type}"] * attack
            if s == 0:
                eta = eta - h["c_defense"] * defence
            out[:, s] = np.exp(eta) * np.bincount(j, mean_minutes[q] / 80 * np.exp(theta[s][q]) * multiplier,
                                                  len(matches))
        return out

    def _home_advantage(self, others: np.ndarray) -> np.ndarray:
        """``(4, n_competitions + 1)``: each competition's home advantage, the pooled one last."""
        pooled = others[self._home_at:self._home_at + 4]
        departure = others[self._home_at + 4:self._G_base].reshape(4, len(self.competitions))
        return pooled[:, None] + np.column_stack([departure, np.zeros(4)])

    def _exported_effects(self, players: np.ndarray, others: np.ndarray):
        """One try and one kicking effect per player, from draws of the fitted latents."""
        return players[:, :self.n_try], players[:, self.n_try:], others

    def sample(self, n_samples: int = 500, seed: int = 42, config: ModelConfig | None = None):
        """``(RugbyModel, InferenceData)`` with draws from the Laplace posterior."""
        if self.mode is None:
            raise ValueError("Call fit() first.")
        m, rng = self.mode, np.random.default_rng(seed)
        nT, nQ, nP, G = self.n_nodes, self.n_positions, self.n_players, self._G
        chol, lower = m.schur
        z = rng.standard_normal((G, n_samples))
        # if S = U'U (or LL') then U^-1 z (L'^-1 z) has covariance S^-1
        dG = sl.solve_triangular(chol, z, lower=lower, trans="T" if lower else "N")
        others = (m.others[:, None] + dG).T
        players = (m.players[:, None] - m.player_inverse @ (m.cross @ dG)
                   + m.player_root @ rng.standard_normal((self.n_try + nP, n_samples))).T
        try_effects, kick_effects, others = self._exported_effects(players, others)

        h, ones = self.hyper, np.ones((1, n_samples))
        kick = np.array([0.0, h["a_penalties"], h["a_conversions"], h["a_drop_goals"]])
        posterior = {
            "beta_player_try_raw": try_effects[None],
            "beta_player_kick_raw": kick_effects[None],
            "sigma_player_try": ones * h["a_try"],
            "sigma_player_kick": ones,
            "lambda_player_try": np.ones((1, n_samples, 4)),
            "lambda_player_kick": np.tile(kick, (1, n_samples, 1)),
            "gamma_team_season_raw": others[None, :, :nT],
            "delta_defense_raw": others[None, :, nT:2 * nT],
            "sigma_team": ones,
            "lambda_team": np.tile([h[f"c_{s}"] for s in SCORE_TYPES], (1, n_samples, 1)),
            "sigma_defense": ones,
            "lambda_defense": ones * h["c_defense"],
            "alpha": others[None, :, 2 * nT:2 * nT + 4],
            "theta_position": others[None, :, 2 * nT + 4:self._home_at].reshape(1, n_samples, 4, nQ),
            "eta_home": np.stack([self._home_advantage(x)[:, :-1] for x in others])[None],
            "eta_mu": others[None, :, self._home_at:self._home_at + 4],
        }
        model = RugbyModel(config or ModelConfig(include_defense=True, separate_kicking_effect=True,
                                                 competition_home_advantage=True))
        model._comp_ids = dict(self.competitions)
        model._player_ids = dict(self.players)
        model._team_season_ids = dict(self.team_seasons)
        model._position_ids = dict(self.positions)
        model._team_ids = {t: i for i, t in enumerate(dict.fromkeys(k[0] for k in self.team_seasons))}
        model._season_ids = {s: i for i, s in enumerate(dict.fromkeys(k[1] for k in self.team_seasons))}
        try:
            trace = az.from_dict(posterior=posterior)
        except TypeError:                                     # ArviZ 1.x takes one nested dict
            trace = az.from_dict({"posterior": posterior})
        model.trace = trace
        return model, trace
