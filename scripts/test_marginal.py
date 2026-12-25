"""Hide try counts in seasons where they are known, and see what the score alone gives back.

In the first three of six complete Celtic League seasons, keep the events of a random quarter of
matches (about the coverage of 2001-08) and then compare three fits:

    full      all events (the reference)
    drop      matches with hidden events left out
    marginal  hidden matches kept, summing over the ways of making each score

    python scripts/test_marginal.py --data-dir ../Rugby-Data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rugby_ranking.model import marginal  # noqa: E402

SEASONS = [f"{y}-{y + 1}" for y in range(2010, 2016)]
HIDDEN_SEASONS = SEASONS[:3]


def load(data_dir: Path) -> pd.DataFrame:
    rows = []
    for season in SEASONS:
        for n, m in enumerate(json.loads((data_dir / "json" / f"celtic-{season}.json").read_text())):
            sides = {s: m[s] for s in ("home", "away")}
            if any(x.get("score") is None or sum(e["value"] for e in x.get("scores") or []) != x["score"]
                   for x in sides.values()):
                continue
            for s, other in (("home", "away"), ("away", "home")):
                kinds = [e["type"].lower() for e in sides[s].get("scores") or []]
                rows.append(dict(
                    match=f"{season}-{n}", season=season, team=sides[s]["team"], opponent=sides[other]["team"],
                    is_home=s == "home", score=sides[s]["score"],
                    tries=sum(k in ("try", "penalty try") for k in kinds),
                    conversions=sum(k == "conversion" for k in kinds),
                    kicks=sum(k in ("penalty", "drop goal") for k in kinds)))
    out = pd.DataFrame(rows)
    bad = out[5 * out.tries + 2 * out.conversions + 3 * out.kicks != out.score]
    # seven-point penalty tries: count the implied conversion
    out.loc[bad.index, "conversions"] += (bad.score - 5 * bad.tries - 2 * bad.conversions - 3 * bad.kicks) // 2
    assert (5 * out.tries + 2 * out.conversions + 3 * out.kicks == out.score).all()
    return out


def draws(trace, name):
    x = trace.posterior[name].stack(s=("chain", "draw")).transpose("s", ...).values
    return x


def max_rhat(trace) -> float:
    names = [v for v in trace.posterior.data_vars if v not in ("log_try", "log_kick")]
    summary = az.rhat({v: trace.posterior[v] for v in names})
    return max(float(np.nanmax(summary[v].values)) for v in names)


def strengths(data, trace):
    """(draws, 2, teams, seasons), centred on each season's mean."""
    x = draws(trace, "strength")
    return x - x.mean(axis=2, keepdims=True)


def rates_for(data_fit, trace, data_new):
    """Rates for rows of ``data_new`` under a fit (same teams and seasons)."""
    st = draws(trace, "strength")
    i, o, s, home = (data_new[k] for k in ("team", "opponent", "season", "home"))
    log_try = (draws(trace, "mu_try")[:, None] + draws(trace, "home_try")[:, None] * home
               + st[:, 0, i, s] - st[:, 1, o, s])
    kick = draws(trace, "kick_sd")
    log_kick = (draws(trace, "mu_kick")[:, None] + draws(trace, "home_kick")[:, None] * home
                + draws(trace, "kick_for")[:, i] * kick[:, :1] + draws(trace, "kick_against")[:, o] * kick[:, 1:])
    return log_try, log_kick, draws(trace, "conversion")


def score_tries(prob, truth):
    """Mean log probability of the true try count, and Brier score of the four-try bonus."""
    logp = np.log(np.maximum(prob[np.arange(len(truth)), truth], 1e-6)).mean()
    bonus = prob[:, 4:].sum(axis=1)
    return logp, np.mean((bonus - (truth >= 4)) ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("../Rugby-Data"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--keep", type=float, default=0.25, help="share of early matches that keep events")
    args = ap.parse_args()
    rows = load(args.data_dir)
    full_data = marginal.prepare(rows)
    print(f"{len(rows) // 2} matches, {len(full_data['teams'])} teams")
    full = marginal.fit(full_data)
    reference = strengths(full_data, full).mean(axis=0)[:, :, :3]
    results = []
    early = rows.loc[rows.season.isin(HIDDEN_SEASONS), "match"].unique()
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        hidden = rows.match.isin(rng.choice(early, size=int(round((1 - args.keep) * len(early))), replace=False))
        masked = rows.copy()
        masked.loc[hidden, ["tries", "conversions", "kicks"]] = np.nan
        truth = rows.tries[hidden].to_numpy()
        blind = marginal.prepare(masked[hidden])   # the hidden rows, as decompositions of their scores
        for name, subset in (("drop", masked[~hidden]), ("marginal", masked)):
            data = marginal.prepare(subset)
            assert data["teams"] == full_data["teams"] and data["seasons"] == full_data["seasons"]
            trace = marginal.fit(data, seed=seed + 1)
            # the hidden rows share the fit's team and season indices
            new = marginal.prepare(masked)
            h = hidden.to_numpy()
            new_hidden = {**blind, **{k: new[k][h] for k in ("team", "opponent", "season", "home")}}
            prob = marginal.try_probabilities(new_hidden, *rates_for(data, trace, new_hidden))
            logp, brier = score_tries(prob, truth)
            st = strengths(data, trace)[:, :, :, :3]
            err = np.sqrt(((st.mean(axis=0) - reference) ** 2).mean(axis=(1, 2)))
            width = (np.quantile(st, 0.95, axis=0) - np.quantile(st, 0.05, axis=0)).mean(axis=(1, 2))
            results.append(dict(seed=seed, fit=name, attack_rmse=err[0], defence_rmse=err[1],
                                attack_width=width[0], defence_width=width[1], try_logp=logp, bonus_brier=brier,
                                divergences=int(trace.sample_stats["diverging"].sum()), max_rhat=max_rhat(trace)))
            print(results[-1], flush=True)
        # baseline: how often each try count goes with this score in the matches that kept events
        seen = rows[~hidden]
        table = pd.crosstab(seen.score, seen.tries)
        base = np.zeros((len(truth), blind["valid"].shape[1] + int(blind["ways"][..., 0].max()) + 1))
        for j, (score, way, ok) in enumerate(zip(rows.score[hidden], blind["ways"], blind["valid"])):
            options = np.unique(way[ok, 0]).astype(int)
            counts = np.array([table.get(n, {}).get(score, 0) for n in options]) + 0.5
            base[j, options] = counts / counts.sum()
        logp, brier = score_tries(base, truth)
        results.append(dict(seed=seed, fit="score lookup", try_logp=logp, bonus_brier=brier))
    print(pd.DataFrame(results).groupby("fit").mean().drop(columns="seed").round(3).T.to_string())
    ref_width = strengths(full_data, full)[:, :, :, :3]
    print("full fit max r-hat", round(max_rhat(full), 3))
    print("full-data interval widths",
          (np.quantile(ref_width, 0.95, axis=0) - np.quantile(ref_width, 0.05, axis=0)).mean(axis=(1, 2)).round(3))


if __name__ == "__main__":
    main()
