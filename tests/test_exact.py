"""The exact (Newton + Laplace) fit of the event-level model."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from rugby_ranking.model import exact as ex  # noqa: E402
from rugby_ranking.model.data import MatchDataset, scorer_candidates  # noqa: E402
from rugby_ranking.model.predictions import MatchPredictor  # noqa: E402
from rugby_ranking.model.strength_rankings import compute_team_rankings  # noqa: E402


def simulate(seed=0, n_teams=6, seasons=3):
    """Every pair plays home and away each season; team try rates differ by a known amount."""
    rng = np.random.default_rng(seed)
    attack = np.linspace(-0.6, 0.6, n_teams)
    rows, counts = [], []
    for y in range(seasons):
        season, match = f"{2020 + y}-{2021 + y}", 0
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                match += 1
                for team, opp, home in ((h, a, True), (a, h, False)):
                    for pos in range(1, 16):
                        rows.append(dict(match_id=f"{season}_{match}", team=f"T{team}", opponent=f"T{opp}",
                                         season=season, date=f"{2020 + y}-{9 + match % 4:02d}-10",
                                         player_name=f"T{team}P{pos}", position=pos, is_home=home,
                                         minutes_played=80, competition="L"))
                        counts.append(rng.poisson([0.25 * np.exp(attack[team]),
                                                   0.2 if pos == 10 else 0.002,
                                                   0.17 if pos == 10 else 0.002, 0.002]))
    return ex.EventData(pd.DataFrame(rows), np.array(counts, dtype=float).T, []), attack


def test_team_covariance_decays_towards_the_club_level():
    k = ex.team_covariance(np.array([2015.0, 2016.0, 2025.0]), f=0.4, ell=4.0)
    assert k[0, 0] == pytest.approx(1.001)
    assert k[0, 1] == pytest.approx(0.6 * np.exp(-0.25) + 0.4)
    assert 0.4 < k[0, 2] < k[0, 1]           # a ten-year gap is ten years, not one step


def test_scorer_candidates_returns_every_player_a_name_fits():
    lineup = ["Liam Williams", "Scott Williams", "George North"]
    assert scorer_candidates(lineup, "Williams") == [0, 1]
    assert scorer_candidates(lineup, "L. Williams") == [0]
    assert scorer_candidates(lineup, "Halfpenny") == []


def test_build_event_data_keeps_shared_scores_and_penalty_tries(tmp_path):
    lineup = {str(i + 1): {"name": n, "on": [0], "off": []}
              for i, n in enumerate(["Liam Williams", "Scott Williams", "George North"])}
    side = lambda team, score, scores: dict(team=team, score=score, lineup=lineup, scores=scores)  # noqa: E731
    match = dict(date="2020-09-05T15:00:00", home=side("Home", 12, [
        dict(type="try", player="Williams", value=5, minute=10),
        dict(type="Penalty Try", player=None, value=7, minute=20)]), away=side("Away", 0, []))
    (tmp_path / "json").mkdir()
    (tmp_path / "json" / "celtic-2020-2021.json").write_text(json.dumps([match]))
    dataset = MatchDataset(str(tmp_path), fuzzy_match_names=False)
    dataset.load_json_files()
    data = ex.build_event_data(dataset, start_year=2011)
    assert len(data.rows) == 6                     # both sides kept, including the one that did not score
    assert data.counts.sum() == 0
    assert sorted(len(ix) for _, ix in data.groups) == [2, 3]


def test_kicking_loadings_are_held_fixed_through_the_search():
    data, _ = simulate(n_teams=4, seasons=2)
    model = ex.ExactModel(data).fit(max_sweeps=1)
    assert model.hyper["c_penalties"] == pytest.approx(1e-3)
    assert model.hyper["c_drop_goals"] == pytest.approx(1e-3)


def test_mode_is_stationary_and_shared_scores_are_counted():
    data, _ = simulate()
    # make one player's tries ambiguous with a team-mate's
    first = np.nonzero(data.counts[0])[0][:20]
    groups = []
    for row in first:
        for _ in range(int(data.counts[0, row])):
            groups.append((0, np.array([row, row + 1 if row % 15 < 14 else row - 1])))
        data.counts[0, row] = 0
    model = ex.ExactModel(ex.EventData(data.rows, data.counts, groups))
    mode = model.find_mode(em_steps=50, tol=1e-10)
    XP, XG = model._design(model.hyper)
    lam = np.exp(np.tile(model._offset, 4) + XP @ mode.players + XG @ mode.others)
    y = data.counts.ravel().copy()
    for _, members in groups:
        y[members] += lam[members] / lam[members].sum()
    assert np.abs(XP.T @ (lam - y) + mode.players).max() < 1e-2


def test_fit_recovers_team_order_and_works_with_the_predictor():
    data, attack = simulate()
    model = ex.ExactModel(data).fit(max_sweeps=2)
    rugby, trace = model.sample(200)
    ranks = compute_team_rankings(MatchPredictor(rugby, trace), season="2022-2023", n_samples=2000, seed=1)
    fitted = ranks.set_index("team")["attack_mean"].reindex([f"T{i}" for i in range(len(attack))])
    assert np.corrcoef(fitted, attack)[0, 1] > 0.9


def test_sample_spread_matches_the_laplace_covariance():
    data, _ = simulate(n_teams=4, seasons=2)
    model = ex.ExactModel(data)
    model.mode = model.find_mode()
    _, trace = model.sample(4000)
    import scipy.linalg as sl

    exact_var = np.diag(sl.cho_solve(model.mode.schur, np.eye(model._G)))[:model.n_nodes]
    drawn = trace.posterior["gamma_team_season_raw"].values[0].var(axis=0)
    assert np.allclose(drawn, exact_var, rtol=0.15)
