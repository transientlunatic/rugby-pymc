"""Forward backtest of the career-stage (ageing) terms of the exact event-level fit.

For each cut date the model is fitted to matches before it and predicts the next twelve months.
Each player is given the average minutes for their position, so the forecast does not use how
long anyone actually played. Hyperparameters are chosen once per variant, on the data before the
first cut date, so no test match informs them.

    python scripts/backtest_career.py --data-dir ../Rugby-Data --variant base --out-dir bt
    python scripts/backtest_career.py --data-dir ../Rugby-Data --variant curve --out-dir bt
    ...
    python scripts/backtest_career.py --summarise --out-dir bt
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

from rugby_ranking.model.career import MAX_STAGE, CareerModel, career_table  # noqa: E402
from rugby_ranking.model.data import MatchDataset  # noqa: E402
from rugby_ranking.model.exact import POINTS, EventData, build_event_data  # noqa: E402

CUTS = ["2022-02-01", "2023-02-01", "2024-02-01", "2025-02-01", "2026-02-01"]
VARIANTS = {
    "base": dict(curve=None, drift=False, trend=False),           # the fit of exact.py
    "trend": dict(curve=None, drift=False, trend=True),
    "curve-notrend": dict(curve="shared", drift=False, trend=False),
    "curve": dict(curve="shared", drift=False, trend=True),
    "curve-position": dict(curve="position", drift=False, trend=True),
    "drift": dict(curve=None, drift=True, trend=True),
    "curve-drift": dict(curve="shared", drift=True, trend=True),
}
# Re-chosen for every variant; the other hyperparameters are taken from the base fit.
REFIT = ("c_tries", "c_defense", "a_try", "f_attack", "ell_attack",
         "sd_curve", "ell_curve", "f_player", "ell_player", "sd_trend")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(args):
    cache = args.out_dir / "data.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    dataset = MatchDataset(str(args.data_dir), fuzzy_match_names=False)
    dataset.load_json_files()
    lineups = dataset.to_dataframe(played_only=True)
    lineups = lineups[(lineups["minutes_played"] > 0) & lineups["position"].between(1, 23)]
    out = build_event_data(dataset, 2011), career_table(lineups)
    pd.to_pickle(out, cache)
    return out


def predict(model: CareerModel, test: np.ndarray):
    """Rates (4, n) with average minutes, and with actual minutes, for the test rows."""
    rows, train, mode, h = model.data.rows, model.train, model.mode, model.hyper
    XP, XG = model._design(h)
    n = model.n
    player = (XP @ mode.players).reshape(4, n)
    rest = (XG @ mode.others).reshape(4, n)
    offset = np.log(rows["minutes_played"].to_numpy(float) / 80.0)

    # a player with no training match gets the training-average multiplier for their position
    seen = np.bincount(model._p[train], minlength=model.n_players) > 0
    new = ~seen[model._p]
    for s in range(4):
        weight = np.exp(offset + rest[s]) * train
        total = np.bincount(model._q, weight * np.exp(player[s]), model.n_positions)
        average = np.log(total / np.bincount(model._q, weight, model.n_positions))
        player[s] = np.where(new, average[model._q], player[s])

    minutes = rows["minutes_played"][train].groupby(rows["position"][train]).mean()
    typical = np.log(rows["position"].map(minutes).fillna(40).to_numpy() / 80.0)
    lam = np.exp(player + rest)
    return lam[:, test] * np.exp(typical[test]), lam[:, test] * np.exp(offset[test]), new[test]


def run_cut(model: CareerModel, data: EventData, cut: pd.Timestamp, test: np.ndarray):
    """``data`` is the full data: the model's own copy has the held-out scores blanked."""
    rows = data.rows.iloc[np.flatnonzero(test)]
    typical, actual, new = predict(model, test)
    index = np.full(model.n, -1)
    index[test] = np.arange(test.sum())

    # what happened, per team-match: named scores plus those shared between several players
    frame = pd.DataFrame({"match_id": rows["match_id"].to_numpy(), "team": rows["team"].to_numpy(),
                          "home": rows["is_home"].to_numpy(), "score": rows["team_score"].to_numpy()})
    for s in range(4):
        frame[f"y{s}"] = data.counts[s, test]
        frame[f"l{s}"] = typical[s]
    for s, members in data.groups:
        if test[members[0]]:
            frame.loc[index[members[0]], f"y{s}"] += 1
    how = {**{f"{k}{s}": "sum" for k in "yl" for s in range(4)}, "home": "first", "score": "first"}
    teams = frame.groupby(["match_id", "team"], sort=False).agg(how).reset_index()

    # player-level try log likelihood given actual minutes (scores with one named scorer only)
    y = data.counts[0, test]
    players = pd.DataFrame({"match_id": frame["match_id"], "team": frame["team"],
                            "player": rows["player_name"].to_numpy(), "stage": model.stage[test],
                            "censored": model.censored[test], "new": new, "tries": y,
                            "rate": actual[0], "ll": y * np.log(actual[0]) - actual[0] - gammaln(y + 1)})
    return teams.assign(cut=str(cut.date())), players.assign(cut=str(cut.date()))


def backtest(args) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, careers = load(args)
    when = pd.to_datetime(data.rows["date"], utc=True)
    kwargs = VARIANTS[args.variant]
    base_file = args.out_dir / "hyper_base.json"
    hyper_file = args.out_dir / f"hyper_{args.variant}.json"
    teams, players, curves, mode = [], [], {}, None
    for cut in CUTS:
        cut = pd.Timestamp(cut, tz="UTC")
        train = (when < cut).to_numpy()
        test = ((when >= cut) & (when < cut + pd.DateOffset(years=1))).to_numpy()
        model = CareerModel(data, careers, train=train, **kwargs)
        t = time.time()
        if hyper_file.exists():
            model.fit(json.loads(hyper_file.read_text()), optimise=False)
        else:
            start = None
            if args.variant != "base":
                while not base_file.exists():
                    time.sleep(60)
                start = json.loads(base_file.read_text())
                model.fixed.update({k: v for k, v in start.items() if k not in REFIT})
            model.fit(start, max_sweeps=args.max_sweeps, verbose=True)
            hyper_file.write_text(json.dumps(model.hyper, indent=1))
        log(f"{args.variant} {cut.date()}: fitted in {time.time() - t:.0f}s, evidence {model.mode.evidence:.1f}")
        a, b = run_cut(model, data, cut, test)
        teams.append(a)
        players.append(b)
        if model.curve:
            curves[str(cut.date())] = model.curve_draws(model.mode.others).tolist()
    pd.to_pickle((pd.concat(teams), pd.concat(players), curves), args.out_dir / f"bt_{args.variant}.pkl")


# -- summary -------------------------------------------------------------------------------------


def matches(teams: pd.DataFrame, seed: int = 1, draws: int = 20000) -> pd.DataFrame:
    """Expected margin and win probability of each match with both sides in the test data."""
    both = teams[teams["home"].astype(bool)].merge(teams[~teams["home"].astype(bool)],
                                                   on=["cut", "match_id"], suffixes=("_h", "_a"))
    rng = np.random.default_rng(seed)
    points = np.array(POINTS)
    win = []
    for row in both[[f"l{s}_{x}" for x in "ha" for s in range(4)]].to_numpy():
        margin = rng.poisson(row[:4], (draws, 4)) @ points - rng.poisson(row[4:], (draws, 4)) @ points
        win.append(((margin > 0).sum() + 0.5 * (margin == 0).sum()) / draws)
    expected = sum(POINTS[s] * (both[f"l{s}_h"] - both[f"l{s}_a"]) for s in range(4))
    return both.assign(margin=both["score_h"] - both["score_a"], expected=expected,
                       p_home=np.clip(win, 0.005, 0.995))


def team_ll(teams: pd.DataFrame) -> pd.Series:
    ll = sum(teams[f"y{s}"] * np.log(teams[f"l{s}"]) - teams[f"l{s}"] - gammaln(teams[f"y{s}"] + 1)
             for s in range(4))
    return pd.Series(ll.to_numpy(), index=pd.MultiIndex.from_frame(teams[["cut", "match_id", "team"]]))


def summarise(out_dir: Path) -> dict:
    results = {v: pd.read_pickle(out_dir / f"bt_{v}.pkl") for v in VARIANTS if (out_dir / f"bt_{v}.pkl").exists()}
    base_ll = team_ll(results["base"][0])
    out = {}
    for name, (teams, players, curves) in results.items():
        diff = team_ll(teams) - base_ll
        by_match = diff.groupby(["cut", "match_id"]).sum()
        m = matches(teams)
        decided = m[m["margin"] != 0]
        won = decided["margin"] > 0
        bins = pd.cut(decided["p_home"], np.linspace(0, 1, 11))
        out[name] = {
            "team_ll_gain": float(diff.sum()),
            "se": float(by_match.std() * np.sqrt(len(by_match))),
            "by_cut": diff.groupby("cut").sum().round(1).to_dict(),
            "try_ratio": float(teams["l0"].sum() / teams["y0"].sum()),
            "player_try_ll": float(players["ll"].sum()),
            "margin_rmse": float(np.sqrt(((m["expected"] - m["margin"]) ** 2).mean())),
            "winner": float(((decided["expected"] > 0) == won).mean()),
            "log_loss": float(-np.where(won, np.log(decided["p_home"]), np.log(1 - decided["p_home"])).mean()),
            "calibration": [[float(g["p_home"].mean()), float((g["margin"] > 0).mean()), int(len(g))]
                            for _, g in decided.groupby(bins, observed=True)],
            "matches": int(len(m)),
            "curves": curves,
        }
        stage = players.assign(stage=players["stage"].where(~players["censored"], -1))
        out[name]["by_stage"] = {int(k): [float(g["rate"].sum()), float(g["tries"].sum()), float(g["ll"].sum())]
                                 for k, g in stage.groupby("stage")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, help="Rugby-Data checkout")
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-sweeps", type=int, default=6)
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if args.summarise:
        out = summarise(args.out_dir)
        (args.out_dir / "summary.json").write_text(json.dumps(out))
        for name, r in out.items():
            print(f"{name:16s} dll {r['team_ll_gain']:8.1f} +- {r['se']:5.1f}  player-try ll {r['player_try_ll']:10.1f}  "
                  f"rmse {r['margin_rmse']:.3f}  winner {r['winner']:.4f}  log loss {r['log_loss']:.4f}  "
                  f"tries pred/actual {r['try_ratio']:.3f}  by cut {r['by_cut']}")
    else:
        backtest(args)


if __name__ == "__main__":
    main()
