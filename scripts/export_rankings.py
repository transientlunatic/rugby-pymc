"""Rank national sides by the probability that one is stronger than another.

Replays ``JointRatingForecaster`` over every Test in a Rugby-Data checkout, carries all sides forward to one
date, and reads the ranking off the joint Gaussian posterior of their ratings.  For two sides

    P(X stronger than Y) = Phi( (mu_X - mu_Y) / sqrt(S_XX + S_YY - 2 S_XY) )

which exceeds 1/2 exactly when mu_X > mu_Y, so "more likely stronger than not" sorts by the posterior mean.
Rank intervals and P(first) come from joint samples.  "Stronger" is about the ratings only: the probability of
winning a match also carries the match noise, and is reported separately (neutral venue).

    python scripts/export_rankings.py --data-dir ../Rugby-Data --out rankings.html --json rankings.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_rating_model as erm  # noqa: E402

from scipy.special import ndtr  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "rankings_template.html"
MIN_MATCHES = 10
ACTIVE_DAYS = 730


def rankings(data_dir: Path, date: pd.Timestamp, samples: int = 200_000, seed: int = 1) -> dict:
    store = erm.MatchStore.from_data_dir(data_dir, exclude_competitions=frozenset())
    m = store.matches
    m = m[~m["home_team"].isin(erm.ess.EXCLUDE) & ~m["away_team"].isin(erm.ess.EXCLUDE)]
    m = erm.tidy(m)
    played = m[m["competition"].map(erm.is_international) & m["home_score"].notna() & m["away_score"].notna()
               & (m["date"] < date)].sort_values("date", kind="stable")
    f = erm.JointRatingForecaster()
    for row in played.itertuples(index=False):
        f._update(row)

    n = pd.concat([played["home_team"], played["away_team"]]).value_counts()
    last = dict(f.last_date)
    teams = [t for t in f.index
             if erm.is_national_side(t) and n[t] >= MIN_MATCHES and (date - last[t]).days <= ACTIVE_DAYS]

    # Every side at the same date: one that has not played for a while has drifted, so is less certain.
    left_out = sorted(t for t in f.index if not erm.is_national_side(t))
    print(f"not national sides: {', '.join(left_out)}", file=sys.stderr)

    state = copy.deepcopy(f)
    season = date.year - int(date.month < 8)
    for t in teams:
        state.advance(t, date, f"{season}-{season + 1}")
    teams.sort(key=lambda t: -state.mean[t])
    idx = [state.index[t] for t in teams]
    mu = np.array([state.mean[t] for t in teams])
    cov = state.cov[np.ix_(idx, idx)]

    var = np.diag(cov)
    diff_var = var[:, None] + var[None, :] - 2 * cov
    np.fill_diagonal(diff_var, 1.0)
    gap = mu[:, None] - mu[None, :]
    stronger = ndtr(gap / np.sqrt(diff_var))
    np.fill_diagonal(stronger, 0.5)
    noise = float(np.sqrt(f._league("end-of-year-internationals")[1]))
    wins = ndtr((gap - 0.5) / np.sqrt(diff_var + noise ** 2))  # margin of 1 or more, neutral ground

    draws = np.random.default_rng(seed).multivariate_normal(mu, cov, size=samples, method="eigh")
    rank = np.argsort(np.argsort(-draws, axis=1), axis=1) + 1
    lo, hi = np.quantile(rank, [0.05, 0.95], axis=0, method="nearest")
    ref = [i for i, t in enumerate(teams) if t in erm.TOP_TIER]
    w = np.eye(len(teams))
    w[:, ref] -= 1.0 / len(ref)
    rel, rel_sd = w @ mu, np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))

    rows = [dict(team=t, matches=int(n[t]), last=last[t].strftime("%Y-%m-%d"),
                 rating=round(float(rel[i]), 2), sd=round(float(rel_sd[i]), 2),
                 expected_rank=round(float(1 + stronger[:, i].sum() - 0.5), 2),
                 rank_lo=int(lo[i]), rank_hi=int(hi[i]), p_first=round(float(np.mean(rank[:, i] == 1)), 4))
            for i, t in enumerate(teams)]
    return dict(
        meta=dict(date=date.strftime("%Y-%m-%d"), n_tests=len(played),
                  last_test=played["date"].max().strftime("%Y-%m-%d"), match_noise=round(noise, 2)),
        teams=rows,
        gap_sd=np.round(np.sqrt(diff_var), 3).tolist(),
        stronger=np.round(stronger, 4).tolist(),
        wins=np.round(wins, 4).tolist(),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="self-contained HTML page")
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    ap.add_argument("--date", default=None, help="date to compare all sides on (default: today)")
    a = ap.parse_args()
    date = erm.utc(a.date) if a.date else erm.utc(pd.Timestamp.now(tz="UTC").normalize())
    out = rankings(a.data_dir, date)
    blob = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(TEMPLATE.read_text().replace("__DATA__", blob.replace("<", "\\u003c")))
    if a.json:
        a.json.write_text(blob)
    print(f"{len(out['teams'])} sides from {out['meta']['n_tests']} Tests -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
