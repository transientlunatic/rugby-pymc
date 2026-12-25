"""Check the exact (Laplace) event-level fit against NUTS on one competition.

NUTS samples the same model with everything free, loadings and team-prior parameters included,
and with shared scores in the likelihood directly (no EM). The team prior is written as its
Markov recursion, which is the same Gaussian process as the covariance used by the exact fit
(without its 1e-3 jitter).

    python scripts/check_exact_with_nuts.py --data-dir ../Rugby-Data --competition premiership \
        --start-year 2017 --out nuts_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rugby_ranking.model import exact as ex  # noqa: E402
from rugby_ranking.model.data import MatchDataset  # noqa: E402


def ou_effects(name: str, model: ex.ExactModel, f, ell):
    """Non-centred club level + Ornstein-Uhlenbeck drift for every team-season node."""
    ordered = [ix[np.argsort(model.times[ix], kind="stable")] for ix in model._by_team]
    longest = max(len(ix) for ix in ordered)
    node = np.zeros((len(ordered), longest), dtype=int)
    live = np.zeros((len(ordered), longest))
    gap = np.full((len(ordered), longest), 1.0)
    for i, ix in enumerate(ordered):
        node[i, : len(ix)], live[i, : len(ix)] = ix, 1.0
        gap[i, 1 : len(ix)] = np.maximum(np.diff(model.times[ix]), 1e-3)
    level = pm.Normal(f"{name}_level", 0, 1, shape=len(ordered))
    eps = pm.Normal(f"{name}_eps", 0, 1, shape=model.n_nodes)
    z = [eps[node[:, 0]]]
    for k in range(1, longest):
        rho = pt.exp(-gap[:, k] / ell)
        z.append(rho * z[-1] + pt.sqrt(1 - rho**2) * eps[node[:, k]])
    values = pt.sqrt(f) * level[:, None] + pt.sqrt(1 - f) * pt.stack(z, axis=1)
    rows, cols = np.nonzero(live)
    out = pt.set_subtensor(pt.zeros(model.n_nodes)[node[rows, cols]], values[rows, cols])
    return pm.Deterministic(name, out)


def build_nuts(model: ex.ExactModel) -> pm.Model:
    data = model.data
    prior = ex._HYPER_PRIOR
    with pm.Model() as nuts:
        theta_h = pm.Normal("theta", prior[:, 0], prior[:, 1], shape=len(ex.HYPER_NAMES))
        h = {n: (pm.math.sigmoid(theta_h[i]) if n.startswith("f_") else pt.exp(theta_h[i]))
             for i, n in enumerate(ex.HYPER_NAMES)}
        h.update({n: pt.constant(v) for n, v in model.fixed.items()})
        for n in ex.HYPER_NAMES:
            pm.Deterministic(n, h[n])
        attack = ou_effects("attack", model, h["f_attack"], h["ell_attack"])
        defence = ou_effects("defence", model, h["f_defense"], h["ell_defense"])
        x_try = pm.Normal("x_try", 0, 1, shape=model.n_players)
        x_kick = pm.Normal("x_kick", 0, 1, shape=model.n_players)
        alpha = pm.Normal("alpha", -2, 1, shape=4)
        position = pm.Normal("position", 0, 0.5, shape=(4, model.n_positions))
        home = pm.Normal("home", 0.1, 0.1, shape=4)

        etas = []
        for s, score_type in enumerate(ex.SCORE_TYPES):
            player = (h["a_try"] * x_try if s == 0 else h[f"a_{score_type}"] * x_kick)[model._p]
            eta = (model._offset + alpha[s] + position[s][model._q] + home[s] * model._home
                   + h[f"c_{score_type}"] * attack[model._t] + player)
            if s == 0:
                eta = eta - h["c_defense"] * defence[model._o]
            etas.append(eta)
        eta = pt.concatenate(etas)
        lam = pt.exp(eta)
        pm.Potential("attributed", pt.sum(data.counts.ravel() * eta) - pt.sum(lam))
        if len(data.groups):
            member = model._group_type[model._member_group] * model.n + model._member_row
            shared = pt.zeros(len(data.groups))
            shared = pt.inc_subtensor(shared[model._member_group], lam[member])
            pm.Potential("shared", pt.sum(pt.log(shared)))
    return nuts


def margins(attack, defence, h, alpha, position):
    """Tries-only expected margin against a reference side, per team-season node."""
    reference = np.exp(alpha + position[:15] + h["a_try"] ** 2 / 2).sum()
    return 6.4 * reference * (np.exp(h["c_tries"] * attack) - np.exp(-h["c_defense"] * defence))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--competition", default="premiership")
    ap.add_argument("--start-year", type=int, default=2017)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=700)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--sampler", default="nutpie", choices=("nutpie", "pymc"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--free-kick-loadings", action="store_true",
                    help="free the team effect on penalties and drop goals (the posterior is then bimodal)")
    args = ap.parse_args()

    dataset = MatchDataset(str(args.data_dir), fuzzy_match_names=False)
    dataset.load_json_files()
    data = ex.build_event_data(dataset, args.start_year, competitions=[args.competition])
    model = ex.ExactModel(data, fixed={} if args.free_kick_loadings else None)
    print(f"{model.n:,} rows, {model.n_players} players, {model.n_nodes} team-seasons", flush=True)
    t = time.time()
    model.fit(verbose=True)
    t_exact = time.time() - t

    t = time.time()
    with build_nuts(model):
        idata = pm.sample(args.draws, tune=args.tune, chains=args.chains, cores=args.chains,
                          nuts_sampler=args.sampler, random_seed=1, target_accept=0.9,
                          progressbar=False)
    t_nuts = time.time() - t

    import arviz as az

    post = idata.posterior
    draws = {k: np.asarray(post[k].values).reshape(-1, *post[k].shape[2:])
             for k in (*ex.HYPER_NAMES, "attack", "defence", "alpha", "position")}
    n = len(draws["alpha"])
    nuts_margin = np.array([
        margins(draws["attack"][i], draws["defence"][i], {k: draws[k][i] for k in ex.HYPER_NAMES},
                draws["alpha"][i, 0], draws["position"][i, 0]) for i in range(n)])

    _, trace = model.sample(2000)
    q = trace.posterior
    exact_margin = np.array([
        margins(q["gamma_team_season_raw"].values[0, i], q["delta_defense_raw"].values[0, i], model.hyper,
                q["alpha"].values[0, i, 0], q["theta_position"].values[0, i, 0]) for i in range(2000)])

    summary = az.summary(idata, var_names=list(ex.HYPER_NAMES), kind="diagnostics")
    seen = np.bincount(model._t, minlength=model.n_nodes) > 100
    a, b = exact_margin.mean(0)[seen], nuts_margin.mean(0)[seen]
    result = dict(
        rows=model.n, players=model.n_players, team_seasons=int(seen.sum()),
        seconds_exact=t_exact, seconds_nuts=t_nuts,
        divergences=int(np.asarray(idata.sample_stats["diverging"].values).sum()),
        max_rhat=float(summary["r_hat"].astype(float).max()),
        min_ess=float(summary["ess_bulk"].astype(float).min()),
        margin_correlation=float(np.corrcoef(a, b)[0, 1]),
        margin_rms_difference=float(np.sqrt(np.mean((a - b) ** 2))),
        margin_median_sd_exact=float(np.median(exact_margin.std(0)[seen])),
        margin_median_sd_nuts=float(np.median(nuts_margin.std(0)[seen])),
        nuts_median_by_chain={k: [float(np.median(np.asarray(post[k].values)[c])) for c in range(args.chains)]
                              for k in ex.HYPER_NAMES},
        hyper={k: dict(exact=model.hyper[k], nuts_median=float(np.median(draws[k])),
                       nuts_5=float(np.quantile(draws[k], 0.05)), nuts_95=float(np.quantile(draws[k], 0.95)))
               for k in ex.HYPER_NAMES},
    )
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
