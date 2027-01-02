"""Export the data behind the blog's "build a prediction" and "learning about a player" figures.

Fits the same model as ``export_model_exploration.py`` (tries from ``model.exact``, kicks from
``model.kicking``) and writes, at the posterior mode:

* ``predict.json`` -- the pieces of a forecast for each team playing in the last six months, so the page
                      can assemble a match from any two sides and any line-ups;
* ``learn.json``   -- for a few players, tries scored and expected of an average player, match by match.

    python scripts/export_model_sketches.py --data-dir ../Rugby-Data --out-dir ../blog/assets/data/rugby-model

The assembled rates are checked against the model's own predictions before anything is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_model_exploration import fit_models  # noqa: E402
from rugby_ranking.model.kicking import _season_year  # noqa: E402

LEAGUES = {"celtic": "United Rugby Championship", "premiership": "Premiership", "top14": "Top 14",
           "pro-d2": "Pro D2", "championship": "RFU Championship", "super-rugby": "Super Rugby",
           "japan-league-one": "Japan League One", "end-of-year-internationals": "Internationals"}
# Internationals are one group of teams, however the Test was labelled; home advantage is that of the key above.
GROUPED = {"end-of-year-internationals": ("end-of-year-internationals", "mid-year-internationals", "six-nations",
                                          "rugby-championship", "nations-cup", "pacific-nations-cup")}
PLAYERS = ["Louis Bielle-Biarrey", "Noah Caluori", "Duhan van der Merwe", "Antoine Dupont", "Ewan Ashman",
           "Finn Russell"]


def prediction_data(rows: pd.DataFrame, exact, km) -> dict:
    mode, h, n_nodes, n_pos = exact.mode, exact.hyper, exact.n_nodes, exact.n_positions
    tries_x, others = mode.players[:exact.n_try], mode.others
    alpha = others[2 * n_nodes:2 * n_nodes + 4]
    theta = others[2 * n_nodes + 4:exact._home_at].reshape(4, n_pos)
    home = exact._home_advantage(others)
    minutes = np.exp(exact._offset) * 80
    mean_minutes = np.bincount(exact._q, minutes, n_pos) / np.bincount(exact._q, minlength=n_pos)

    latest = rows["when"].max()
    date = latest.isoformat()
    year = int(_season_year([date])[0])
    positions = []
    for shirt, q in sorted(exact.positions.items(), key=lambda kv: int(kv[0])):
        k = km.positions[shirt]
        positions.append(dict(j=int(shirt), theta=float(theta[0][q]), mins=float(mean_minutes[q]),
                              shirt=float(km.shirt[k]), kmins=float(km.mean_minutes[k])))

    # two years, so that a league without line-ups for its newest season is still there (the newest
    # season it has is used below); Test sides must have played in the last year
    recent = rows[rows["when"] > latest - pd.Timedelta(days=730)]
    season_start = pd.Timedelta(days=487)
    comps, lasts = {}, {}
    for comp, label in LEAGUES.items():
        teams = {}
        names = GROUPED.get(comp, (comp,))
        entered = recent[recent["competition"].isin(names)]
        if comp in GROUPED:
            entered = entered[entered["when"] > latest - pd.Timedelta(days=365)]
        elif len(entered):        # a league: the clubs in its newest season
            entered = entered[entered["season"] == entered["season"].max()]
        if entered.empty:
            continue
        # a league that finished last summer keeps that season's penalty trend
        comp_year = int(_season_year([entered["when"].max().isoformat()])[0])
        for team, g in entered.groupby("team"):
            season = g.sort_values("when")["season"].iloc[-1]
            node = exact.team_seasons[(team, season)]
            kick_node, trend = km._teams.get((team, season)), km._trend.get((comp, comp_year))
            if kick_node is None or trend is None:
                continue
            every = rows[(rows["team"] == team) & (rows["when"] > g["when"].max() - season_start)]
            last = every[every["competition"].isin(names)].sort_values("when")
            if last.empty:
                continue
            last = last[last["match_id"] == last["match_id"].iloc[-1]]
            squad = {}
            for name, played in every.groupby("player_name"):
                i, k = exact.players[name], km.players[name]
                squad[name] = dict(n=name, x=round(float(tries_x[i]), 4), ch=round(float(km.choice[k]), 3),
                                   ke=round(float(km.kicker_effect[k]), 4), acc=round(float(km.accuracy[k]), 4),
                                   apps=int(len(played)), shirts=sorted({int(v) for v in played["position"]}))
            lineup = {int(j): n for j, n in zip(last["position"], last["player_name"])}
            teams[team] = dict(season=season, att=float(others[node]), dfn=float(others[n_nodes + node]),
                               pen=float(km.team_effect[kick_node]), lineup=lineup,
                               date=str(last["date"].iloc[0])[:10],
                               squad=sorted(squad.values(), key=lambda p: -p["apps"]))
        trend = km._trend.get((comp, comp_year))
        if len(teams) >= 2:
            if comp not in GROUPED and entered["when"].max() < latest - pd.Timedelta(days=365):
                label = f"{label} ({entered['when'].max().year} line-ups)"
            lasts[comp] = entered["when"].max().isoformat()
            comps[comp] = dict(label=label, home=float(home[0][exact.competitions[comp]]),
                               trend=float(km.trend_effect[trend]), teams=teams)

    out = dict(date=date[:10], comps=comps, pos=positions, alpha=float(alpha[0]), c_tries=h["c_tries"],
               c_def=h["c_defense"], a_try=h["a_try"], kint=float(km.intercept), khome=float(km.home),
               drop=km.drop_goal_rate, ptry=km.penalty_try_share)
    check(out, exact, km, year, lasts)
    return out


def check(out: dict, exact, km, year: int, lasts: dict) -> None:
    """Assemble one match per competition as the page does and compare with the model."""
    shirts = {p["j"]: p for p in out["pos"]}
    for comp, c in out["comps"].items():
        season = f"{year - 1}-{year}"
        current = [t for t in c["teams"] if c["teams"][t]["season"] == season]
        if len(current) < 2:
            continue
        a, b = current[:2]
        games = pd.DataFrame([dict(team=t, opponent=o, season=season, competition=comp, date=lasts[comp], is_home=home)
                              for t, o, home in ((a, b, True), (b, a, False))])
        lineups = pd.DataFrame([dict(match=i, player_name=n, position=j)
                                for i, t in enumerate((a, b)) for j, n in c["teams"][t]["lineup"].items()])
        lineups["position"] = lineups["position"].astype(type(next(iter(exact.positions))))
        rates, kick = exact.predict_rates(games, lineups), km.predict(games, lineups)
        for i, (t, o, home) in enumerate(((a, b, 1), (b, a, 0))):
            team, squad = c["teams"][t], {p["n"]: p for p in c["teams"][t]["squad"]}
            names = list(team["lineup"].items())
            tries = np.exp(out["alpha"] + c["home"] * home + out["c_tries"] * team["att"]
                           - out["c_def"] * c["teams"][o]["dfn"]) * sum(
                shirts[j]["mins"] / 80 * np.exp(shirts[j]["theta"] + out["a_try"] * squad[n]["x"]) for j, n in names)
            u = np.array([squad[n]["ch"] + shirts[j]["shirt"] + np.log(shirts[j]["kmins"] / 80) for j, n in names])
            share = np.exp(u) / np.exp(u).sum()
            pens = np.exp(out["kint"] + out["khome"] * home + c["trend"] + team["pen"]
                          + sum(s * squad[n]["ke"] for s, (_, n) in zip(share, names)))
            if not np.allclose([tries, pens], [rates[i, 0], kick["penalty_rate"].iloc[i]], rtol=0.02):
                raise ValueError(f"{comp} {t}: assembled {tries:.3f} tries, {pens:.3f} penalties; "
                                 f"model {rates[i, 0]:.3f}, {kick['penalty_rate'].iloc[i]:.3f}")


def learning_data(rows: pd.DataFrame, exact) -> dict:
    """Tries (ambiguous scorers shared out) and the number an average player would be expected to score."""
    mode, h = exact.mode, exact.hyper
    XP, XG = exact._design(h)
    lam = np.exp(np.tile(exact._offset, 4) + XP @ mode.players + XG @ mode.others)
    member = exact._group_type[exact._member_group] * exact.n + exact._member_row
    shared = np.bincount(exact._member_group, lam[member], len(exact._group_type))
    y = exact.data.counts.ravel() + np.bincount(member, lam[member] / shared[exact._member_group], 4 * exact.n)
    players = []
    for name in PLAYERS:
        g = rows[rows["player_name"] == name].sort_values("when")
        if g.empty:
            continue
        average = lam[g.index.to_numpy()] / np.exp(h["a_try"] * mode.players[exact.players[name]])
        players.append(dict(n=name, m=[[str(d)[:10], round(float(a), 3), round(float(b), 4)]
                                       for d, a, b in zip(g["date"], y[g.index], average)]))
    return dict(a=h["a_try"], players=players)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="Rugby-Data checkout")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hyper-file", type=Path, help="JSON of try-model hyperparameters to reuse or write")
    args = ap.parse_args()

    rows, exact, km, _, _ = fit_models(args.data_dir, args.hyper_file, 2)
    rows = rows.assign(when=pd.to_datetime(rows["date"], utc=True))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("predict", prediction_data(rows, exact, km)), ("learn", learning_data(rows, exact))):
        path = args.out_dir / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
        print(f"wrote {path} ({path.stat().st_size // 1000} kB)")


if __name__ == "__main__":
    main()
