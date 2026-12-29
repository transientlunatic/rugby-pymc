"""Export what the event-level model has learned, for the blog's model-exploration plots.

Fits the model used for forecasts (tries from ``model.exact``, kicking from ``model.kicking``) and writes:

* ``rugby_model.json``        -- scoring rates by jersey number, home advantage for each competition,
                                 the hyperparameters, and the raw home record by competition and season.
* ``rugby_players.json``      -- per player: try-scoring effect and conversion success, with 90% credible
                                 intervals, and what the player actually did.
* ``rugby_team_effects.json`` -- per team-season attack and defence, aligned to ``league_placings.json``.
* with ``--strengths``, the event-level (``bayes``) series of ``rugby_strengths.json`` is replaced:
  the expected margin of each team-season against an average side of its own competition.

    python scripts/export_model_exploration.py --data-dir ../Rugby-Data --out-dir ../blog/_data \
        --players-out ../blog/data/rugby_players.json --strengths ../blog/_data/rugby_strengths.json

Try effects are on the log-rate scale of a Poisson model, so ``exp(effect) - 1`` is a proportional change
in a rate, relative to an average player in the same position (players) or an average side (teams).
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

from export_strength_series import CANON  # noqa: E402

SCORE_TYPES = ("tries", "penalties", "conversions", "drop_goals")
POSITIONS = {
    1: "Loosehead prop", 2: "Hooker", 3: "Tighthead prop", 4: "Lock", 5: "Lock", 6: "Flanker", 7: "Flanker",
    8: "Number eight", 9: "Scrum-half", 10: "Fly-half", 11: "Left wing", 12: "Inside centre",
    13: "Outside centre", 14: "Right wing", 15: "Full-back", 16: "Replacement hooker",
    17: "Replacement prop", 18: "Replacement prop", 19: "Replacement lock", 20: "Replacement back row",
    21: "Replacement scrum-half", 22: "Replacement fly-half", 23: "Replacement back",
}
# a coarser grouping for filtering players
GROUPS = {1: "Front row", 2: "Front row", 3: "Front row", 4: "Second row", 5: "Second row", 6: "Back row",
          7: "Back row", 8: "Back row", 9: "Half-backs", 10: "Half-backs", 11: "Back three", 12: "Centres",
          13: "Centres", 14: "Back three", 15: "Back three"}
REPLACEMENT_AS = {16: 2, 17: 1, 18: 3, 19: 4, 20: 7, 21: 9, 22: 10, 23: 15}
EMPIRICAL_COMPETITIONS = ("celtic", "premiership", "top14", "pro-d2", "championship", "super-rugby",
                          "euro-champions", "euro-challenge")


def stat(a: np.ndarray, scale: float = 1.0, digits: int = 3):
    """[mean, 5th, 95th percentile] of draws along axis 0: floats for 1-D draws, arrays for 2-D."""
    lo, hi = np.percentile(a, [5, 95], axis=0)
    out = [np.round(np.asarray(x) * scale, digits) for x in (a.mean(axis=0), lo, hi)]
    return [float(x) for x in out] if a.ndim == 1 else out


def draws(post, name: str) -> np.ndarray:
    v = post[name].values
    return v.reshape(-1, *v.shape[2:])


def fit_models(data_dir: Path, hyper_file: Path | None, n_draws: int):
    """The exact try model and the kicking model, fitted to every recorded match."""
    from rugby_ranking.model.data import MatchDataset
    from rugby_ranking.model.exact import ExactModel, build_event_data
    from rugby_ranking.model.kicking import KickingModel, build_kicking_data

    dataset = MatchDataset(str(data_dir), fuzzy_match_names=False)
    dataset.load_json_files()
    data = build_event_data(dataset)
    exact = ExactModel(data)
    hyper = json.loads(hyper_file.read_text()) if hyper_file and hyper_file.exists() else None
    exact.fit(hyper=hyper, optimise=hyper is None, verbose=True)
    if hyper_file and hyper is None:
        hyper_file.write_text(json.dumps(exact.hyper, indent=1))
    model, trace = exact.sample(n_draws)
    kicks = KickingModel(build_kicking_data(dataset, data.rows)).fit(tune=True, verbose=True)
    return data.rows.reset_index(drop=True), exact, kicks, model, trace.posterior


def model_params(post, model, exact, kicks, df: pd.DataFrame) -> dict:
    alpha, theta = draws(post, "alpha"), draws(post, "theta_position")
    home = draws(post, "eta_home")                      # (draws, score type, competition)
    pooled = draws(post, "eta_mu")
    pos_ids = {int(k): v for k, v in model._position_ids.items()}      # jersey number -> index
    order = sorted(pos_ids)
    # expected scores per 80 minutes for an average player and side, playing away
    rate = {s: {str(p): stat(np.exp(alpha[:, i] + theta[:, i, pos_ids[p]])) for p in order}
            for i, s in enumerate(SCORE_TYPES)}

    def uplift(x):
        return stat(np.exp(x) - 1, 100, 1)

    comps = {c: dict(tries=uplift(home[:, 0, i])) for c, i in model._comp_ids.items()}
    # the average over the matches actually played: each competition weighted by its number of home sides
    games = df[df["is_home"].astype(bool)].groupby("competition")["match_id"].nunique()
    weight = np.array([games.get(c, 0) for c in model._comp_ids], dtype=float)
    typical = np.expm1(home[:, 0, list(model._comp_ids.values())]) @ (weight / weight.sum())
    z = 1.6448536
    pen = [round(100 * float(np.expm1(kicks.home + k * kicks.home_sd)), 1) for k in (0, -z, z)]

    # drop goals have no home term in the model, so this one is read off the data (Beta posterior)
    tm = kicks.data.team_matches
    k = int(tm.loc[tm["is_home"], "drop_goals"].sum())
    n = int(tm["drop_goals"].sum())
    share = np.random.default_rng(0).beta(k + 1, n - k + 1, 20000)
    drops = stat(share / (1 - share) - 1, 100, 1)

    return dict(
        score_types=list(SCORE_TYPES),
        positions=[dict(n=p, label=POSITIONS.get(p, str(p))) for p in order],
        rate_per_80=rate,
        home=dict(match_tries=stat(typical, 100, 1), pooled_tries=uplift(pooled[:, 0]), competitions=comps, penalties=pen,
                  drop_goals=drops, n_drop_goals=n),
        base_accuracy=round(100 * kicks.base_accuracy, 1),
        hyper={k: round(float(v), 3) for k, v in exact.hyper.items()},
    )


def empirical_home(data_dir: Path) -> list[dict]:
    from rugby_ranking.forecast.store import MatchStore

    m = MatchStore.from_data_dir(data_dir).played
    m = m[m["competition"].isin(EMPIRICAL_COMPETITIONS)].copy()
    m["margin"] = m["home_score"] - m["away_score"]
    out = []
    for (comp, season), g in m.groupby(["competition", "season"]):
        if len(g) < 40:
            continue
        decided = g[g["margin"] != 0]
        out.append(dict(competition=comp, season=season, n=int(len(g)),
                        home_win_pct=round(100 * float((g["margin"] > 0).mean() + 0.5 * (g["margin"] == 0).mean()), 1),
                        margin=round(float(g["margin"].mean()), 2),
                        margin_se=round(float(g["margin"].std(ddof=1) / np.sqrt(len(g))), 2),
                        home_pts=round(float(g["home_score"].mean()), 2), away_pts=round(float(g["away_score"].mean()), 2),
                        decided=int(len(decided))))
    return out


def players(post, model, kicks, df: pd.DataFrame, min_minutes: float) -> list[dict]:
    beta = draws(post, "beta_player_try_raw") * draws(post, "sigma_player_try")[:, None]
    ids = model._player_ids

    df = df.sort_values("date")
    by = df.groupby("player_name")
    tot = by.agg(minutes=("minutes_played", "sum"), games=("match_id", "nunique"), tries=("tries", "sum"),
                 pens=("penalties", "sum"), cons=("conversions", "sum"), team=("team", "last"),
                 season=("season", "last"), first=("season", "first"))
    # main position: the jersey with the most minutes among 1-15 (replacements count as the starter they cover)
    pos = df.assign(p=df["position"].replace(REPLACEMENT_AS).astype(int))
    main = pos.groupby(["player_name", "p"])["minutes_played"].sum().reset_index().sort_values("minutes_played") \
        .groupby("player_name").tail(1).set_index("player_name")["p"]
    tot = tot[tot["minutes"] >= min_minutes]

    idx = np.array([ids[n] for n in tot.index])
    te = stat(np.exp(beta[:, idx]) - 1, 100, 1)
    # conversion success: Laplace posterior on the logit scale
    j = np.array([kicks.players[n] for n in tot.index])
    mean, sd, z = kicks.accuracy_logit[j], kicks.accuracy_logit_sd[j], 1.6448536
    ke = [np.round(100 / (1 + np.exp(-(mean + k * sd))), 1) for k in (0, -z, z)]
    out = []
    for i, (name, r) in enumerate(tot.iterrows()):
        p = int(main.get(name, 0))
        out.append(dict(n=name, t=r["team"], s=r["season"], f=r["first"], m=int(r["minutes"]), g=int(r["games"]),
                        p=p, grp=GROUPS.get(p, "Other"), tr=int(r["tries"]), pk=int(r["pens"]), cv=int(r["cons"]),
                        te=[float(x[i]) for x in te], ke=[float(x[i]) for x in ke]))
    return out


def team_strengths(post, model, exact, kicks, df: pd.DataFrame) -> list[dict]:
    """Expected margin of each team-season against an average side of its main competition, neutral venue.

    The interval carries the posterior of the try model (attack, defence and players); the kicking
    rates are held at their posterior mode.
    """
    nodes = model._team_season_ids
    alpha, theta = draws(post, "alpha")[:, 0], draws(post, "theta_position")[:, 0]
    attack = draws(post, "gamma_team_season_raw") * exact.hyper["c_tries"]
    defence = draws(post, "delta_defense_raw") * exact.hyper["c_defense"]
    beta = draws(post, "beta_player_try_raw") * exact.hyper["a_try"]
    home = draws(post, "eta_home")[:, 0]
    n_draws = len(alpha)

    keys = list(zip(df["match_id"], df["team"]))
    match, uniques = pd.factorize(pd.Series(keys))
    node_of_row = np.array([nodes[k] for k in zip(df["team"], df["season"])])
    node = np.zeros(len(uniques), dtype=int)
    node[match] = node_of_row
    q = df["position"].map(model._position_ids).to_numpy(dtype=int)
    p = df["player_name"].map(model._player_ids).to_numpy(dtype=int)
    minutes = df["minutes_played"].to_numpy(dtype=float) / 80

    present = np.unique(node)
    count = np.bincount(node, minlength=len(nodes))
    lineup = np.zeros((n_draws, len(nodes)))
    for d in range(n_draws):                            # try weight of each team-season's usual side
        per_match = np.bincount(match, minutes * np.exp(theta[d, q] + beta[d, p]), len(uniques))
        lineup[d, present] = np.bincount(node, per_match, len(nodes))[present] / count[present]

    tm = kicks.data.team_matches
    lineups = kicks.data.rows[["match", "player_name", "position"]]
    pred = kicks.predict(tm.assign(is_home=False), lineups)
    at = np.array([nodes[k] for k in zip(tm["team"], tm["season"])])
    n_kick = np.bincount(at, minlength=len(nodes))
    per_node = lambda x: np.bincount(at, x, len(nodes)) / np.maximum(n_kick, 1)  # noqa: E731
    penalty = per_node(pred["penalty_rate"].to_numpy() * np.exp(kicks.home / 2))
    conversion = per_node(pred["conversion_prob"].to_numpy())

    main = df.groupby(["team", "season", "competition"])["match_id"].nunique().reset_index() \
        .sort_values("match_id").groupby(["team", "season"]).tail(1)
    out = []
    for (comp, season), g in main.groupby(["competition", "season"]):
        ix = np.array([nodes[(t, season)] for t in g["team"]])
        venue = np.exp(home[:, model._comp_ids[comp]] / 2)
        ref_lineup, ref_attack, ref_defence = lineup[:, ix].mean(1), attack[:, ix].mean(1), defence[:, ix].mean(1)
        for team, i in zip(g["team"], ix):
            scored = venue * lineup[:, i] * np.exp(alpha + attack[:, i] - ref_defence)
            conceded = venue * ref_lineup * np.exp(alpha + ref_attack - defence[:, i])
            margin = (scored * (5 + 2 * conversion[i]) - conceded * (5 + 2 * conversion[ix].mean())
                      + 3 * (penalty[i] - penalty[ix].mean()))
            lo, hi = np.percentile(margin, [5, 95])
            out.append(dict(team=team, season=season, ref_margin_mean=float(margin.mean()),
                            ref_margin_lower=float(lo), ref_margin_upper=float(hi), n_matches=int(count[i])))
    return out


def update_strengths(path: Path, rows: list[dict], data_dir: Path, min_matches: int = 8) -> int:
    """Replace the ``bayes`` entry of every team-season in the strength chart's data."""
    placings = json.load(open(data_dir / "dashboard/data/league_placings.json"))
    table = {(CANON.get(r["team"], r["team"]), r["season"]): r for r in rows if r["n_matches"] >= min_matches}
    full = {(lg["league"], s["season"], t["short"]): t["team"]
            for lg in placings for s in lg["seasons"] for t in s["table"]}
    data, found = json.load(open(path)), 0
    for lg in data:
        for s in lg["seasons"]:
            for t in s["teams"]:
                r = table.get((full.get((lg["league"], s["season"], t["team"])), s["season"]))
                t["bayes"] = None if r is None else dict(
                    mean=round(r["ref_margin_mean"], 2), lo=round(r["ref_margin_lower"], 2),
                    hi=round(r["ref_margin_upper"], 2))
                found += r is not None
    path.write_text(json.dumps(data, separators=(",", ":")))
    return found


def team_effects(post, model, exact, df: pd.DataFrame, data_dir: Path, min_matches: int = 8) -> list[dict]:
    placings = json.load(open(data_dir / "dashboard/data/league_placings.json"))
    attack = stat(draws(post, "gamma_team_season_raw") * exact.hyper["c_tries"])
    defence = stat(draws(post, "delta_defense_raw") * exact.hyper["c_defense"])
    count = df.groupby(["team", "season"])["match_id"].nunique()
    rows = {(CANON.get(t, t), s): i for (t, s), i in model._team_season_ids.items()
            if count.get((t, s), 0) >= min_matches}
    out = []
    for lg in placings:
        seasons = []
        for s in lg["seasons"]:
            teams = []
            for t in s["table"]:
                i = rows.get((t["team"], s["season"]))
                if i is not None:
                    teams.append(dict(team=t["short"], pos=t["position"],
                                      a=[float(x[i]) for x in attack], d=[float(x[i]) for x in defence]))
            if teams:
                seasons.append(dict(season=s["season"], status=s["status"], teams=teams))
        out.append(dict(league=lg["league"], label=lg["label"], seasons=seasons))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="Rugby-Data checkout")
    ap.add_argument("--out-dir", type=Path, required=True, help="the blog's _data directory")
    ap.add_argument("--players-out", type=Path, required=True, help="the blog's data/rugby_players.json")
    ap.add_argument("--strengths", type=Path, help="rugby_strengths.json whose event-level series to replace")
    ap.add_argument("--hyper-file", type=Path, help="JSON of try-model hyperparameters to reuse or write")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--min-minutes", type=float, default=900, help="players below this are not exported")
    args = ap.parse_args()

    df, exact, kicks, model, post = fit_models(args.data_dir, args.hyper_file, args.draws)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    params = model_params(post, model, exact, kicks, df)
    params["home_empirical"] = empirical_home(args.data_dir)
    params["n_players"], params["n_team_seasons"] = len(model._player_ids), len(model._team_season_ids)
    params["n_player_matches"] = int(len(df))
    (args.out_dir / "rugby_model.json").write_text(json.dumps(params, separators=(",", ":")))
    pl = players(post, model, kicks, df, args.min_minutes)
    args.players_out.write_text(json.dumps(pl, separators=(",", ":")))
    te = team_effects(post, model, exact, df, args.data_dir)
    (args.out_dir / "rugby_team_effects.json").write_text(json.dumps(te, separators=(",", ":")))
    print(f"wrote model parameters, {len(pl)} players, {sum(len(s['teams']) for lg in te for s in lg['seasons'])} team-seasons")
    if args.strengths:
        n = update_strengths(args.strengths, team_strengths(post, model, exact, kicks, df), args.data_dir)
        print(f"event-level strengths for {n} team-seasons")


if __name__ == "__main__":
    main()
