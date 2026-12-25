"""Forward backtest: the exact event model alone, against its tries plus ``model.kicking``.

For each cut date both are fitted on matches before it and predict the following year from the
named lineups. Hyperparameters are chosen once, on matches before the first cut. The score-only
model is refitted at each cut for comparison.

    python scripts/backtest_kicking.py --data-dir ../Rugby-Data --out backtest_kicking.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rugby_ranking.forecast.store import MatchStore  # noqa: E402
from rugby_ranking.model import exact as ex  # noqa: E402
from rugby_ranking.model import score_only as so  # noqa: E402
from rugby_ranking.model.data import MatchDataset  # noqa: E402
from rugby_ranking.model.kicking import KickingData, KickingModel, build_kicking_data  # noqa: E402

LEAGUES = ["celtic", "premiership", "top14", "pro-d2", "championship", "super-rugby"]


def poisson(y, rate):
    return y * np.log(rate) - rate - gammaln(y + 1)


def binomial(k, n, p):
    n = np.maximum(n, k)
    return k * np.log(p) + (n - k) * np.log1p(-p) + gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def score_only_margins(matches: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    date = pd.to_datetime(matches["date"], utc=True)
    train = matches[date < cut]
    test = matches[(date >= cut) & (date < cut + pd.DateOffset(years=1))]
    data = so.prepare(train)
    cfg = so.ScoreOnlyConfig()
    _, post = so.fit(so.build(data, cfg), cfg, n_samples=300)
    mean = lambda name: post.posterior[name].mean(("chain", "draw")).values  # noqa: E731
    strength, base, home = mean("strength"), mean("base"), mean("home")
    teams = {e: i for i, e in enumerate(data["ents"])}
    comps = {c: i for i, c in enumerate(data["comps"])}
    rows = []
    for r in test.itertuples():
        if r.competition not in comps:
            continue
        c = comps[r.competition]
        h, a = teams.get((r.competition, r.home_team)), teams.get((r.competition, r.away_team))
        s = lambda e, k: 0.0 if e is None else strength[k, e, -1]  # noqa: E731
        margin = (np.exp(base[c] + home[c] + s(h, 0) - s(a, 1)) - np.exp(base[c] + s(a, 0) - s(h, 1)))
        rows.append((pd.to_datetime(r.date, utc=True).date(), r.home_team, r.away_team, margin))
    return pd.DataFrame(rows, columns=["day", "home_team", "away_team", "score_only"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", default="2022-02-01,2023-02-01,2024-02-01,2025-02-01,2026-02-01")
    args = ap.parse_args()
    cuts = [pd.Timestamp(c, tz="UTC") for c in args.cuts.split(",")]

    dataset = MatchDataset(str(args.data_dir), fuzzy_match_names=False)
    dataset.load_json_files()
    events = ex.build_event_data(dataset)
    kicking: KickingData = build_kicking_data(dataset, events.rows)
    tm, rows = kicking.team_matches, kicking.rows
    when = pd.to_datetime(tm["date"], utc=True)
    matches = MatchStore.from_data_dir(args.data_dir).played
    matches = matches[matches["competition"].isin(LEAGUES)]
    points = {}
    for m in dataset.matches:
        points[(m.match_id, m.home_team)] = m.home_score
        points[(m.match_id, m.away_team)] = m.away_score

    hyper, settings, results, margins = None, None, [], []
    for cut in cuts:
        t = time.time()
        train_rows = (pd.to_datetime(events.rows["date"], utc=True) < cut).to_numpy()
        keep = np.nonzero(train_rows)[0]
        position = np.full(len(train_rows), -1)
        position[keep] = np.arange(len(keep))
        groups = [(k, position[ix][position[ix] >= 0]) for k, ix in events.groups if train_rows[ix[0]]]
        model = ex.ExactModel(ex.EventData(events.rows.iloc[keep].reset_index(drop=True),
                                           events.counts[:, keep], groups))
        model.fit(hyper=hyper, optimise=hyper is None)
        hyper = model.hyper

        kick = KickingModel(kicking, settings).fit(before=cut, tune=settings is None, verbose=True)
        settings = kick.settings

        test = np.nonzero(((when >= cut) & (when < cut + pd.DateOffset(years=1))).to_numpy())[0]
        games = tm.iloc[test].reset_index(drop=True)
        lineups = rows[rows["match"].isin(test)]
        lineups = lineups.assign(match=lineups["match"].map({j: i for i, j in enumerate(test)}))[
            ["match", "player_name", "position"]]
        lineups = lineups[lineups["position"].isin(model.positions)]
        rates = model.predict_rates(games, lineups)
        k = kick.predict(games, lineups)
        lam, p = k["penalty_rate"].to_numpy(), k["conversion_prob"].to_numpy()
        tries = rates[:, 0]
        r = games[["match_id", "team", "is_home"]].copy()
        r["cut"] = str(cut.date())
        r["day"] = pd.to_datetime(games["date"], utc=True).dt.date
        r["actual"] = [points[(g.match_id, g.team)] for g in games.itertuples()]
        r["event"] = rates @ np.array(ex.POINTS)
        share = kick.penalty_try_share
        r["kicking"] = (5 * tries + 2 * tries * ((1 - share) * p + share) + 3 * lam + 3 * kick.drop_goal_rate)
        r["pen_event"] = poisson(games["penalties"].to_numpy(), rates[:, 1])
        r["pen_kicking"] = poisson(games["penalties"].to_numpy(), lam)
        r["conv_event"] = poisson(games["conversions"].to_numpy(), rates[:, 2])
        attempts = (games["tries"] - games["penalty_tries"]).to_numpy()
        r["conv_kicking"] = binomial(games["conversions"].to_numpy(), attempts, p)
        r["penalties"], r["pred_pen_event"], r["pred_pen_kicking"] = games["penalties"], rates[:, 1], lam
        results.append(r)
        margins.append(score_only_margins(matches, cut).assign(cut=str(cut.date())))
        print(f"{cut.date()}: {len(games)} team-matches, {time.time() - t:.0f}s", flush=True)

    r = pd.concat(results, ignore_index=True)
    home = r[r["is_home"]].merge(r[~r["is_home"]], on=["cut", "match_id"], suffixes=("", "_away"))
    home = home.merge(pd.concat(margins).drop_duplicates(["cut", "day", "home_team", "away_team"]),
                      left_on=["cut", "day", "team", "team_away"],
                      right_on=["cut", "day", "home_team", "away_team"])
    actual = home["actual"] - home["actual_away"]
    errors, summary = {}, {"team_matches": len(r), "matches": len(home)}
    for name, predicted in (("event", home["event"] - home["event_away"]),
                            ("kicking", home["kicking"] - home["kicking_away"]),
                            ("score_only", home["score_only"])):
        errors[name] = (predicted - actual) ** 2
        summary[name] = dict(rmse=float(np.sqrt(errors[name].mean())),
                             winner=float(((predicted > 0) == (actual > 0))[actual != 0].mean()))
    for a, b in (("kicking", "event"), ("kicking", "score_only")):
        d = errors[a] - errors[b]
        summary[f"mse_{a}_minus_{b}"] = [float(d.mean()), float(d.std() / np.sqrt(len(d)))]
    for kind in ("pen", "conv"):
        d = r[f"{kind}_kicking"] - r[f"{kind}_event"]
        by_match = d.groupby([r["cut"], r["match_id"]]).sum()
        summary[f"{kind}_loglik_gain"] = [float(d.sum()), float(by_match.std() * np.sqrt(len(by_match)))]
    summary["penalties_predicted_over_actual"] = {
        n: float(r[f"pred_pen_{n}"].sum() / r["penalties"].sum()) for n in ("event", "kicking")}
    summary["hyper"], summary["settings"] = hyper, settings
    args.out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
