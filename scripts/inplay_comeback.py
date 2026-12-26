"""Fit the in-play scoring model, backtest it and build the comeback explorer.

    python scripts/inplay_comeback.py --data-dir ../Rugby-Data/json --out comeback.html

Add ``--backtest-from 2024-07-01`` to print held-out log loss.  ``--d3`` inlines a
local copy of d3 so the page works offline; otherwise it loads from a CDN.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Load the module by path: it needs only numpy, not the package's PyMC imports.
_spec = importlib.util.spec_from_file_location("inplay", HERE.parent / "rugby_ranking/model/inplay.py")
inplay = importlib.util.module_from_spec(_spec)
sys.modules["inplay"] = inplay
_spec.loader.exec_module(inplay)

OBSERVED_SINCE = "2019-07-01"


def deficit_at(match, minute):
    """Home margin at the start of ``minute``."""
    return sum(v if side == 0 else -v for t, side, _, v in match.plays if t < minute)


def backtest(matches, split):
    train = [m for m in matches if m.date < split]
    test = [m for m in matches if m.date >= split and m.plays is not None]
    season = inplay.season_of(max(m.date for m in train))
    minutes = (21, 41, 51, 61, 71, 76)
    print(f"held out: {len(test)} matches from {split}")
    for name, kw in [("minute only", dict(score_effect=False, strength=False)),
                     ("+ margin", dict(strength=False)),
                     ("+ margin + strength", {}),
                     ("+ strength", dict(score_effect=False))]:
        coef, conv = inplay.fit(train, **kw).point()
        tables, loss = {}, []
        for m in test:
            z = round(m.z * 2) / 2
            if z not in tables:
                tables[z] = inplay.outcome_tables(coef, conv, z=z, home=1, season=season)
            win, draw = tables[z]
            result = int(np.sign(m.home_score - m.away_score))
            row = []
            for t in minutes:
                k = int(np.clip(deficit_at(m, t), -90, 90)) + 90
                p = {1: win[t - 1, 0, k], 0: draw[t - 1, 0, k]}
                p[-1] = 1 - p[1] - p[0]
                row.append(-np.log(max(p[result], 1e-6)))
            loss.append(row)
        loss = np.array(loss)
        print(f"  {name:22s} log loss {loss.mean():.4f}  by minute {dict(zip(minutes, loss.mean(0).round(3)))}")


def observed(matches):
    """A side's results by (margin -21..21, minute), and scoring in close games."""
    counts = np.zeros((43, 80, 3))  # n, wins, draws
    scored = np.zeros((80, 2))
    team_minutes = np.zeros(80)  # with the score within 3 points
    for m in matches:
        if m.plays is None or m.date < OBSERVED_SINCE:
            continue
        tried = {((t, side), k) for t, side, k, _ in m.plays}
        final = m.home_score - m.away_score
        margin = 0
        by_minute = {}
        for t, side, _, v in m.plays:
            by_minute[t] = by_minute.get(t, 0) + (v if side == 0 else -v)
        for t in range(1, 81):
            if margin == 0:  # count a level match once, split between the sides
                counts[21, t - 1] += (1, 0.5 * (final != 0), final == 0)
            elif abs(margin) <= 21:
                for sign in (1, -1):  # the home side's view, then the away side's
                    counts[21 + sign * margin, t - 1] += (1, sign * final > 0, final == 0)
            if abs(margin) <= 3:
                team_minutes[t - 1] += 2
                for j, kind in enumerate(inplay.KINDS):
                    scored[t - 1, j] += sum(((t, side), kind) in tried for side in (0, 1))
            margin += by_minute.get(t, 0)
    return counts.tolist(), (scored / team_minutes[:, None]).round(5).tolist()


def payload(matches, draws=100):
    model = inplay.fit(matches)
    coef, conv = model.sample(draws)
    counts, scored = observed(matches)
    used = [m for m in matches if m.plays is not None]
    return {
        "coef": {k: np.round(v, 4).tolist() for k, v in coef.items()},
        "conv": np.round(conv, 4).tolist(),
        "layout": {
            "minutes": inplay.N_MINUTES, "bins": inplay.N_BINS,
            "edges": inplay.MARGIN_EDGES.tolist(), "phases": list(inplay.PHASE_STARTS),
            "home": inplay.HOME, "strength": inplay.STRENGTH,
            "firstSeason": inplay.FIRST_SEASON, "seasons": inplay.N_SEASONS,
        },
        "observed": counts,
        "scored": scored,
        "nMatches": len(used),
        "lastDate": max(m.date for m in used)[:10],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="comeback.html")
    parser.add_argument("--d3", help="path to d3.min.js to inline")
    parser.add_argument("--backtest-from")
    args = parser.parse_args()

    matches = inplay.load_matches(args.data_dir)
    inplay.add_strengths(matches)
    if args.backtest_from:
        backtest(matches, args.backtest_from)

    d3 = (f"<script>{Path(args.d3).read_text()}</script>" if args.d3 else
          '<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>')
    page = (HERE / "inplay_explorer.html").read_text()
    data = json.dumps(payload(matches), separators=(",", ":"))
    Path(args.out).write_text(page.replace("<!--D3-->", d3).replace("__DATA__", data))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
