"""
In-play scoring model: how often each team scores in each minute, and hence
the chance of winning from any score at any time.

Each team, in each minute, can score a try (5 or 7 points) or a kick (penalty
or drop goal, 3 points). The log rate of each depends on the minute, the
scoring team's current points margin (which matters more late in the game),
home advantage, the pre-match strength difference and the season (scoring has
changed a lot since 2008, so season effects follow a random walk).  The posterior is taken
as the Laplace approximation about the mode, which is very good here because
there are many thousands of events per parameter block.  Win probabilities are
then exact, by backward recursion over the score margin.

Only numpy is needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_MINUTES = 80  # minute 80 also holds all play after the 80-minute mark
MAX_MARGIN = 90
KINDS = ("try", "kick")
# Lower edges of the margin bins, from the scoring team's point of view.
MARGIN_EDGES = np.array([-999, -21, -14, -10, -7, -3, 0, 1, 4, 8, 11, 15, 22])
N_BINS = len(MARGIN_EDGES)
PHASE_STARTS = (1, 61, 71, 76, 80)
N_PHASES = len(PHASE_STARTS)
FIRST_SEASON, LAST_SEASON = 2008, 2026  # earlier matches count as 2008
N_SEASONS = LAST_SEASON - FIRST_SEASON + 1
N_STATE = N_MINUTES + N_BINS * (1 + N_PHASES)  # minute and margin columns
HOME, STRENGTH = N_STATE, N_STATE + 1
N_COEF = N_STATE + 2 + N_SEASONS


def season_of(date):
    """Season starting year (July to June), as an index from FIRST_SEASON."""
    year = int(date[:4]) - (int(date[5:7]) < 7)
    return min(max(year, FIRST_SEASON), LAST_SEASON) - FIRST_SEASON


def margin_bin(margin):
    return np.searchsorted(MARGIN_EDGES, margin, side="right") - 1


def phase_of(minute):
    return np.searchsorted(PHASE_STARTS, minute, side="right") - 1


@dataclass
class Match:
    date: str
    home: str
    away: str
    home_score: int
    away_score: int
    # (minute, side, kind, points), side 0 = home; None if events are incomplete
    plays: list | None
    n_conversions: int = 0
    n_conversion_tries: int = 0
    z: float = 0.0  # pre-match expected home margin / 10, without home advantage


def _plays(match):
    """Scoring plays with conversions folded into their tries, or None."""
    plays, converted, tries = [], 0, 0
    for side, key in enumerate(("home", "away")):
        team = match[key]
        events = team.get("scores") or []
        if sum(e.get("value") or 0 for e in events) != int(team["score"]):
            return None
        if any(e.get("minute") is None for e in events):
            return None
        open_tries = []
        for e in sorted(events, key=lambda e: (e["minute"], (e.get("type") or "").lower() != "try")):
            kind = (e.get("type") or "").lower()
            value = int(e.get("value") or 0)
            minute = min(max(int(e["minute"]), 1), N_MINUTES)
            if kind == "try":
                open_tries.append(len(plays))
                plays.append([minute, side, "try", value])
                tries += 1
            elif kind == "penalty try":
                plays.append([minute, side, "try", value])
            elif kind == "conversion" and value:
                if not open_tries:
                    return None
                plays[open_tries.pop()][3] += value
                converted += 1
            elif value == 3:
                plays.append([minute, side, "kick", value])
            elif value:
                return None
    total = int(match["home"]["score"]) + int(match["away"]["score"])
    if total and (not plays or (total > 20 and max(p[0] for p in plays) <= 40)):
        return None
    if len(plays) > 3 and len({p[0] for p in plays}) <= 2:
        return None  # placeholder minutes
    return [tuple(p) for p in sorted(plays)], converted, tries


def load_matches(data_dir) -> list[Match]:
    """All played matches in date order, de-duplicated."""
    seen, out = set(), []
    for path in sorted(Path(data_dir).glob("*.json")):
        records = json.loads(path.read_text())
        if not isinstance(records, list):
            continue
        for m in records:
            h, a = m.get("home", {}), m.get("away", {})
            if h.get("score") is None or a.get("score") is None or m.get("status") == "void":
                continue
            key = (m["date"][:10], h["team"].strip(), a["team"].strip())
            if key in seen:
                continue
            seen.add(key)
            parsed = _plays(m)
            plays, conv, tries = parsed if parsed else (None, 0, 0)
            out.append(Match(*key, int(h["score"]), int(a["score"]), plays, conv, tries))
    return sorted(out, key=lambda m: (m.date, m.home))


def add_strengths(matches, home_adv=4.0, gain=0.08, new_gain=0.2):
    """
    Sequential points-margin rating; each match gets ``z`` from earlier matches only.

    This is a simple covariate, not the project's Bayesian strength model.
    """
    rating, played = {}, {}
    for m in matches:
        rh, ra = rating.get(m.home, 0.0), rating.get(m.away, 0.0)
        m.z = (rh - ra) / 10.0
        error = np.clip(m.home_score - m.away_score, -40, 40) - (rh - ra + home_adv)
        for team, sign in ((m.home, 1), (m.away, -1)):
            n = played.get(team, 0)
            step = new_gain if n < 10 else gain
            rating[team] = rating.get(team, 0.0) + sign * step * error
            played[team] = n + 1
    return rating


def cells(matches, z_width=0.5):
    """
    Aggregate team-minutes into cells of equal covariates.

    Returns arrays (minute, bin, home, z, season), exposure and counts[cell, kind].
    """
    cols = {k: [] for k in ("minute", "bin", "home", "z", "season", "try", "kick")}
    minutes = np.arange(1, N_MINUTES + 1)
    for m in matches:
        if m.plays is None:
            continue
        pts = np.zeros((2, N_MINUTES + 1))
        n = {k: np.zeros((2, N_MINUTES)) for k in KINDS}
        for minute, side, kind, value in m.plays:
            pts[side, minute] += value
            n[kind][side, minute - 1] += 1
        before = np.cumsum(pts, axis=1)[:, :-1]  # score at the start of each minute
        for side, sign in ((0, 1), (1, -1)):
            cols["minute"].append(minutes)
            cols["bin"].append(margin_bin(sign * (before[0] - before[1])))
            cols["home"].append(np.full(N_MINUTES, 1 - side))
            cols["z"].append(np.full(N_MINUTES, np.clip(np.round(sign * m.z / z_width), -8, 8)))
            cols["season"].append(np.full(N_MINUTES, season_of(m.date)))
            for k in KINDS:
                cols[k].append(n[k][side])
    cols = {k: np.concatenate(v).astype(int) for k, v in cols.items()}
    key = np.stack([cols["minute"], cols["bin"], cols["home"], cols["z"], cols["season"]], axis=1)
    uniq, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    exposure = np.bincount(inverse)
    counts = np.stack([np.bincount(inverse, weights=cols[k]) for k in KINDS], axis=1)
    x = uniq.astype(float)
    x[:, 3] *= z_width
    return x, exposure, counts


def _design(x, score_effect, strength):
    """Columns: 80 minute effects, margin, margin x phase, home, strength, season."""
    minute, mbin = x[:, 0].astype(int), x[:, 1].astype(int)
    n = len(x)
    X = np.zeros((n, N_COEF))
    rows = np.arange(n)
    X[rows, minute - 1] = 1
    if score_effect:
        X[rows, N_MINUTES + mbin] = 1
        X[rows, N_MINUTES + N_BINS * (1 + phase_of(minute)) + mbin] = 1
    X[:, HOME] = x[:, 2]
    if strength:
        X[:, STRENGTH] = x[:, 3]
    X[rows, STRENGTH + 1 + x[:, 4].astype(int)] = 1
    return X


def _prior(rate):
    """Gaussian prior (mean, precision) on the coefficients of one kind of play."""
    mean, Q = np.zeros(N_COEF), np.zeros((N_COEF, N_COEF))

    def tie(i, j, sd):
        w = sd**-2
        Q[i, i] += w
        Q[j, j] += w
        Q[i, j] -= w
        Q[j, i] -= w

    # Baseline: a random walk in the minute, broken at the special minutes
    # (kick-off, either side of half time, and the last minute).
    mean[:N_MINUTES] = np.log(rate)
    Q[np.arange(N_MINUTES), np.arange(N_MINUTES)] += 2.0**-2
    for i in range(N_MINUTES - 1):
        if {i + 1, i + 2} & {1, 40, 41, 80}:
            continue
        tie(i, i + 1, 0.08)
    main = np.arange(N_MINUTES, N_MINUTES + N_BINS)
    Q[main, main] += 0.5**-2
    for i in main[:-1]:
        tie(i, i + 1, 0.25)
    inter = np.arange(N_MINUTES + N_BINS, N_STATE)
    Q[inter, inter] += 0.2**-2
    Q[HOME, HOME] += 1.0
    Q[STRENGTH, STRENGTH] += 1.0
    seasons = np.arange(STRENGTH + 1, N_COEF)
    Q[seasons, seasons] += 0.3**-2
    for i in seasons[:-1]:
        tie(i, i + 1, 0.05)
    return mean, Q


def _fit_poisson(X, exposure, y, mean, Q, iterations=50):
    beta = mean.copy()

    def log_post(b):
        eta = X @ b
        d = b - mean
        return y @ eta - exposure @ np.exp(eta) - 0.5 * d @ Q @ d

    current = log_post(beta)
    for _ in range(iterations):
        mu = exposure * np.exp(X @ beta)
        grad = X.T @ (y - mu) - Q @ (beta - mean)
        hess = (X * mu[:, None]).T @ X + Q
        step = np.linalg.solve(hess, grad)
        size = 1.0
        while (new := log_post(beta + size * step)) < current - 1e-9 and size > 1e-6:
            size /= 2
        beta, current = beta + size * step, new
        if np.abs(step).max() < 1e-7:
            break
    mu = exposure * np.exp(X @ beta)
    cov = np.linalg.inv((X * mu[:, None]).T @ X + Q)
    return beta, cov


@dataclass
class InPlayModel:
    mean: dict
    cov: dict
    conversion: tuple  # Beta posterior (a, b)

    def sample(self, n, seed=0):
        """Posterior draws as dict kind -> (n, p), and conversion probability (n,)."""
        rng = np.random.default_rng(seed)
        coef = {k: rng.multivariate_normal(self.mean[k], self.cov[k], size=n, method="cholesky")
                for k in KINDS}
        return coef, rng.beta(*self.conversion, size=n)

    def point(self):
        a, b = self.conversion
        return {k: self.mean[k][None] for k in KINDS}, np.array([a / (a + b)])


def fit(matches, score_effect=True, strength=True) -> InPlayModel:
    x, exposure, counts = cells(matches)
    X = _design(x, score_effect, strength)
    mean, cov = {}, {}
    for j, kind in enumerate(KINDS):
        rate = counts[:, j].sum() / exposure.sum()
        mean[kind], cov[kind] = _fit_poisson(X, exposure, counts[:, j], *_prior(rate))
        if not score_effect:  # unused columns must not add prior noise to draws
            off = np.arange(N_MINUTES, N_STATE)
            cov[kind][off, off] = 1e-12
    used = [m for m in matches if m.plays is not None]
    conv = sum(m.n_conversions for m in used)
    tries = sum(m.n_conversion_tries for m in used)
    return InPlayModel(mean, cov, (1 + conv, 1 + tries - conv))


def log_rates(coef, minute, home, z, season):
    """Log rate per minute, shape (draws, margin bins)."""
    main = coef[:, N_MINUTES:N_MINUTES + N_BINS]
    start = N_MINUTES + N_BINS * (1 + phase_of(minute))
    inter = coef[:, start:start + N_BINS]
    other = coef[:, HOME] * home + coef[:, STRENGTH] * z + coef[:, STRENGTH + 1 + season]
    return coef[:, minute - 1, None] + main + inter + other[:, None]


def outcome_tables(coef, p_conv, z=0.0, home=0.5, season=N_SEASONS - 1):
    """
    P(win) and P(draw) for the first team, from every (minute, margin).

    ``z`` is that team's pre-match strength advantage (expected margin / 10) and
    ``home`` is 1 at home, 0 away, 0.5 for an average of the two.  Returns two
    arrays of shape (81, draws, margins); row t-1 is the state at the start of
    minute t, and row 80 is full time.
    """
    n = len(p_conv)
    margins = np.arange(-MAX_MARGIN, MAX_MARGIN + 1)
    size = len(margins)
    win = np.zeros((N_MINUTES + 1, n, size))
    draw = np.zeros_like(win)
    win[N_MINUTES] = margins > 0
    draw[N_MINUTES] = margins == 0
    own_bin, other_bin = margin_bin(margins), margin_bin(-margins)
    points = (0, 3, 5, 7)
    shifted = {
        d: np.clip(np.arange(size) + d, 0, size - 1)
        for d in {a - b for a in points for b in points}
    }
    for t in range(N_MINUTES, 0, -1):
        probs = []
        for h, zz, mbin in ((home, z, own_bin), (1 - home, -z, other_bin)):
            lt = np.exp(log_rates(coef["try"], t, h, zz, season))[:, mbin]
            lk = np.exp(log_rates(coef["kick"], t, h, zz, season))[:, mbin]
            total = lt + lk
            none = np.exp(-total)  # at most one scoring play per team per minute
            any_ = (1 - none) / total
            probs.append((none, any_ * lk, any_ * lt * (1 - p_conv[:, None]), any_ * lt * p_conv[:, None]))
        for table in (win, draw):
            nxt = table[t]
            acc = 0.0
            for i, a in enumerate(points):
                inner = sum(probs[1][j] * nxt[:, shifted[a - b]] for j, b in enumerate(points))
                acc = acc + probs[0][i] * inner
            table[t - 1] = acc
    return win, draw
