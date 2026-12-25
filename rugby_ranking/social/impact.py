"""Player impact from the trained Bayesian model's player effects.

The joint model gives every player a try-scoring effect and a kicking effect, both on the
log scale relative to an average player in the same position (``beta_player_try`` and
``beta_player_kick``). Impact here is the points per 80 minutes those effects add over
an average player wearing the same shirt:

    impact = base_try_points * (exp(beta_try) - 1) + base_kick_points * (exp(beta_kick) - 1)

where the base rates are the observed points per start for that shirt number in the
matches supplied, and "average" is the start-weighted geometric mean of exp(beta) over everyone who has
worn that shirt (kicking effects sit far from zero for goal-kickers, and an arithmetic
mean over a heavy right tail would put every normal kicker below average).
The mean and a 90% credible interval are taken over posterior draws.

Only the try-scoring effect is used. The kicking effect follows a player to every shirt and
the model treats players as kicking independently, so it cannot tell that a team has one
goal-kicker at a time (a former fly-half now at full-back keeps a huge kicking effect). The
goal-kicker is instead named from who took the kicks in the team's recent matches.

The checkpoint is the one the weekly training workflow in Rugby-Data uploads as the
``model-checkpoint-weekly`` Actions artifact (``trace.nc`` + ``metadata.pkl``).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KICK_TYPES = {"Conversion", "Penalty", "Drop goal", "Drop Goal"}
SHIRTS = range(1, 16)


@dataclass
class Impact:
    mean: float
    lo: float
    hi: float


class PlayerImpact:
    def __init__(self, checkpoint_dir, matches):
        import xarray as xr

        d = Path(checkpoint_dir)
        meta = pickle.load(open(d / "metadata.pkl", "rb"))
        self.ids = meta["player_ids"]
        post = xr.open_datatree(d / "trace.nc")["posterior"].to_dataset().stack(s=("chain", "draw"))
        score_types = list(meta["model_config"].score_types)
        ti = score_types.index("tries")
        self._try = (post["sigma_player_try"].values * post["lambda_player_try"].values[ti])[:, None] \
            * post["beta_player_try_raw"].transpose("s", ...).values
        kick = [score_types.index(k) for k in ("conversions", "penalties") if k in score_types]
        self._kick = (post["sigma_player_kick"].values * post["lambda_player_kick"].values[kick].mean(0))[:, None] \
            * post["beta_player_kick_raw"].transpose("s", ...).values
        self.base, self._ref = self._base_rates(matches)
        self._ref_draws = {}
        for n, w in self._ref.items():
            idx = [self.ids[p] for p in w if p in self.ids]
            wt = np.array([w[p] for p in w if p in self.ids], float)
            if idx:
                self._ref_draws[n] = tuple(np.exp((b[:, idx] * wt).sum(1) / wt.sum()) for b in (self._try, self._kick))

    @staticmethod
    def _base_rates(matches):
        starts = {n: 0 for n in SHIRTS}
        worn = {n: {} for n in SHIRTS}
        tries = {n: 0.0 for n in SHIRTS}
        kicks = {n: 0.0 for n in SHIRTS}
        for m in matches:
            for lineup, scores in ((m.home_lineup, m.home_scores), (m.away_lineup, m.away_scores)):
                if not lineup or not scores:
                    continue
                num_of = {p["name"]: int(n) for n, p in lineup.items() if p.get("name") and str(n).isdigit() and 1 <= int(n) <= 15}
                for who, n in num_of.items():
                    starts[n] += 1
                    worn[n][who] = worn[n].get(who, 0) + 1
                for e in scores:
                    n = num_of.get(e.get("player"))
                    if n is None:
                        continue
                    if e.get("type") == "Try":
                        tries[n] += e.get("value", 5)
                    elif e.get("type") in KICK_TYPES:
                        kicks[n] += e.get("value", 0)
        return {n: (tries[n] / max(starts[n], 1), kicks[n] / max(starts[n], 1)) for n in SHIRTS}, worn

    def impacts(self, xv):
        """Impact for a starting XV, ``[(name, shirt), ...]`` -> ``{shirt: Impact}``.

        Per posterior draw, the try points a typical XV scores is shared out
        in proportion to ``base_n * exp(beta - reference_n)``; a player's impact is their share
        minus the base for their shirt. Sharing out a fixed total keeps one player's
        poorly-identified effect from claiming more than the whole team scores.
        """
        out = {}
        rows = [(n, self.ids.get(name)) for name, n in xv if n in self.base]
        known = [(n, i) for n, i in rows if i is not None]
        if not known:
            return out
        draws = {n: np.zeros(self._try.shape[0]) for n, _ in known}
        for k, beta in enumerate((self._try,)):  # try-scoring only: see module note
            base = {n: self.base[n][k] for n, _ in rows}
            total = sum(base.values())
            w = {n: base[n] * np.exp(beta[:, i] - np.log(self._ref_draws[n][k])) for n, i in known}
            w.update({n: np.full(beta.shape[0], base[n]) for n, i in rows if i is None})
            denom = sum(w.values())
            for n, _ in known:
                draws[n] += total * w[n] / denom - base[n]
        for n, d in draws.items():
            lo, hi = np.percentile(d, [5, 95])
            out[n] = Impact(float(d.mean()), float(lo), float(hi))
        return out
