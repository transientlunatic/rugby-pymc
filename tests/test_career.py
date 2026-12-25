"""Career-stage (ageing) terms of the exact event-level fit."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from rugby_ranking.model import career, exact as ex  # noqa: E402
from rugby_ranking.model.predictions import MatchPredictor  # noqa: E402


def appearances(rows):
    return pd.DataFrame(rows, columns=["player_name", "date", "competition"])


def test_career_table_counts_seasons_censors_early_starts_and_splits_long_gaps():
    squad = [(f"filler{i}", f"{y}-10-{i % 28 + 1:02d}", "L") for y in (2000, 2001, 2012) for i in range(28)]
    squad += [(f"x{i}", f"{y}-11-{i + 1:02d}", "L") for y in (2000, 2001, 2012) for i in range(5)]
    table = career.career_table(appearances(squad + [
        ("Old Hand", "2000-10-01", "L"),
        ("Rookie", "2001-09-01", "L"), ("Rookie", "2002-03-01", "L"),   # one August-to-July season
        ("Rookie", "2003-09-01", "L"),                                  # a missed year does not count
        ("Namesake", "2001-10-01", "L"), ("Namesake", "2012-10-01", "L"),
    ])).set_index(["player_name", "year"])
    assert table.loc[("Old Hand", 2000), "censored"]
    assert not table.loc[("Rookie", 2001), "censored"]
    assert table.loc["Rookie", "stage"].tolist() == [0, 1]
    assert table.loc["Namesake", "stage"].tolist() == [0, 0]


def simulate(curve, seed=0, n_players=300):
    """Players start in different years and score tries at a rate that follows ``curve``."""
    rng = np.random.default_rng(seed)
    rows, counts = [], []
    for p in range(n_players):
        start, ability = 2012 + rng.integers(0, 5), rng.normal(0, 0.3)
        for stage in range(len(curve)):
            for game in range(12):
                team = p % 4
                rows.append(dict(match_id=f"{start + stage}_{game}", team=f"T{team}", opponent=f"T{(team + 1) % 4}",
                                 season=str(start + stage), date=f"{start + stage}-{9 + game % 4:02d}-10",
                                 player_name=f"P{p}", position=1 + p % 15, is_home=game % 2 == 0,
                                 minutes_played=80, competition="L"))
                counts.append(rng.poisson([0.3 * np.exp(ability + curve[stage]), 0.01, 0.01, 0.001]))
    data = ex.EventData(pd.DataFrame(rows), np.array(counts, dtype=float).T, [])
    careers = pd.DataFrame(dict(player_name=data.rows["player_name"],
                                year=career.rugby_year(data.rows["date"]))).drop_duplicates()
    careers["stage"] = careers.groupby("player_name").cumcount()
    careers["censored"] = False
    return data, careers


def test_recovers_a_rise_and_fall_with_career_stage():
    truth = np.array([-0.4, -0.1, 0.1, 0.15, 0.1, -0.05, -0.3])
    data, careers = simulate(truth)
    model = career.CareerModel(data, careers, drift=False, trend=False)
    mode = model.find_mode()
    fitted = model.curve_draws(mode.others)[0, :len(truth)]
    assert np.abs((fitted - fitted.mean()) - (truth - truth.mean())).max() < 0.12


def test_switched_off_it_is_the_exact_model():
    data, careers = simulate(np.zeros(3), n_players=40)
    plain = ex.ExactModel(data).find_mode()
    off = career.CareerModel(data, careers, curve=None, drift=False, trend=False).find_mode()
    assert off.evidence == pytest.approx(plain.evidence)


def test_held_out_rows_do_not_inform_the_fit():
    data, careers = simulate(np.zeros(4), n_players=60)
    train = data.rows["date"] < "2016-01-01"
    changed = ex.EventData(data.rows, np.where(train, data.counts, data.counts + 3), [])
    modes = [career.CareerModel(d, careers, train=train.to_numpy()).find_mode() for d in (data, changed)]
    assert np.allclose(modes[0].others, modes[1].others)
    assert np.allclose(modes[0].players, modes[1].players)


def test_drift_mode_is_stationary_and_works_with_the_predictor():
    data, careers = simulate(np.zeros(3), n_players=40)
    model = career.CareerModel(data, careers, curve="position")
    mode = model.find_mode(em_steps=50, tol=1e-10)
    XP, XG = model._design(model.hyper)
    lam = np.exp(np.tile(model._offset, 4) + XP @ mode.players + XG @ mode.others)
    precision, _ = model._player_precision(model.hyper)
    assert np.abs(XP.T @ (lam - data.counts.ravel()) + precision @ mode.players).max() < 1e-2
    model.mode = mode
    rugby, trace = model.sample(50)
    assert trace.posterior["beta_player_try_raw"].shape[-1] == model.n_players
    assert rugby._player_ids and MatchPredictor(rugby, trace)


def test_player_block_inverse_matches_a_dense_inverse():
    import scipy.sparse as sp

    prior = sp.block_diag([np.array([[2.0, -0.5], [-0.5, 2.0]]), np.eye(1),
                           np.array([[3.0, 1.0], [1.0, 3.0]])]).tocsr()
    diag = np.arange(1.0, 6.0)
    inverse, logdet, root = ex.PlayerBlock(prior).invert(diag)
    dense = prior.toarray() + np.diag(diag)
    assert np.allclose(inverse.toarray(), np.linalg.inv(dense))
    assert logdet == pytest.approx(np.linalg.slogdet(dense)[1])
    assert np.allclose((root @ root.T).toarray(), np.linalg.inv(dense))


def test_backtest_scores_against_the_held_out_events_not_the_blanked_ones():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "backtest_career", Path(__file__).resolve().parent.parent / "scripts" / "backtest_career.py")
    backtest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backtest)

    data, careers = simulate(np.zeros(4), n_players=60)
    data.rows["team_score"] = 20
    test = (data.rows["date"] >= "2017-01-01").to_numpy()
    model = career.CareerModel(data, careers, train=~test, drift=False)
    model.mode = model.find_mode()
    teams, players = backtest.run_cut(model, data, pd.Timestamp("2017-01-01"), test)
    assert teams["y0"].sum() == data.counts[0, test].sum() > 0
    assert players["tries"].sum() > 0
