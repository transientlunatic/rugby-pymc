"""The kicking model: who kicks, conversions, and penalty goals."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from rugby_ranking.model import exact as ex  # noqa: E402
from rugby_ranking.model import kicking as kk  # noqa: E402
from rugby_ranking.model.data import MatchDataset  # noqa: E402


def simulate(seed=0, n_teams=6, seasons=3):
    """Shirt 10 kicks; team T0 wins many penalties; shirt 15 is the second choice."""
    rng = np.random.default_rng(seed)
    rows, table, kicks = [], [], []
    for y in range(seasons):
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                for team, opp, home in ((h, a, True), (a, h, False)):
                    j = len(table)
                    date = f"{2020 + y}-{9 + j % 4:02d}-10"
                    tries = rng.poisson(3)
                    made = rng.binomial(tries, 0.9 if team == 1 else 0.6)
                    penalties = rng.poisson(4.0 if team == 0 else 1.2)
                    table.append(dict(match_id=f"{y}_{h}_{a}", team=f"T{team}", opponent=f"T{opp}", competition="L",
                                      season=f"{2020 + y}-{2021 + y}", date=date, is_home=home, tries=tries,
                                      penalty_tries=0, conversions=made, penalties=penalties, drop_goals=0))
                    for pos in (9, 10, 15):
                        rows.append(dict(match=j, player_name=f"T{team}P{pos}", position=pos, minutes_played=80))
                        kicks.append([made, penalties, tries - made, 0] if pos == 10 else [0, 0, 0, 0])
    return kk.KickingData(pd.DataFrame(rows), pd.DataFrame(table), np.array(kicks, dtype=float), [])


def lineup(team, positions=(9, 10, 15)):
    return pd.DataFrame(dict(match=0, player_name=[f"{team}P{p}" for p in positions], position=list(positions)))


def game(team, season="2023-2024"):
    return pd.DataFrame([dict(team=team, season=season, competition="L", date="2023-10-01", is_home=True)])


@pytest.fixture(scope="module")
def fitted():
    return kk.KickingModel(simulate()).fit()


def test_the_duty_goes_to_one_kicker(fitted):
    share = fitted.shares(lineup("T2"), 1)
    assert share[1] > 0.9 and share.sum() == pytest.approx(1)


def test_team_and_kicker_show_up_in_predictions(fitted):
    high, low = fitted.predict(game("T0"), lineup("T0")), fitted.predict(game("T2"), lineup("T2"))
    assert high["penalty_rate"][0] > 2 * low["penalty_rate"][0]
    accurate = fitted.predict(game("T1"), lineup("T1"))
    assert accurate["conversion_prob"][0] > low["conversion_prob"][0] + 0.05


def test_unknown_team_and_players_fall_back_to_the_priors(fitted):
    out = fitted.predict(game("Newcomers", "2030-2031"), lineup("Newcomers"))
    assert np.isfinite(out.to_numpy()).all()
    assert out["conversion_prob"][0] == pytest.approx(fitted.base_accuracy)


def test_fit_ignores_matches_after_the_cut():
    data = simulate()
    early = kk.KickingModel(data).fit(before="2022-01-01")
    changed = data.team_matches["date"] >= "2022-01-01"
    data.team_matches.loc[changed, "penalties"] = 20
    again = kk.KickingModel(data).fit(before="2022-01-01")
    a, b = early.predict(game("T2"), lineup("T2")), again.predict(game("T2"), lineup("T2"))
    assert a["penalty_rate"][0] == pytest.approx(b["penalty_rate"][0])


def test_build_kicking_data_reads_kicks_and_misses(tmp_path):
    xv = {str(n): {"name": name, "on": [0], "off": []} for n, name in ((10, "Owen Smith"), (15, "Ben Jones"))}
    side = lambda team, score, scores: dict(team=team, score=score, lineup=xv, scores=scores)  # noqa: E731
    events = [dict(type="try", player="Jones", value=5), dict(type="Missed conversion", player="Smith"),
              dict(type="penalty", player="Smith", value=3), dict(type="Penalty Try", value=7)]
    match = dict(date="2020-09-05T15:00:00", home=side("Home", 15, events), away=side("Away", 0, []))
    (tmp_path / "json").mkdir()
    (tmp_path / "json" / "celtic-2020-2021.json").write_text(json.dumps([match]))
    dataset = MatchDataset(str(tmp_path), fuzzy_match_names=False)
    dataset.load_json_files()
    data = kk.build_kicking_data(dataset, ex.build_event_data(dataset).rows)
    home = data.team_matches.set_index("team").loc["Home"]
    assert (home["tries"], home["penalty_tries"], home["conversions"], home["penalties"]) == (2, 1, 0, 1)
    assert data.kicks.sum(axis=0).tolist() == [0, 1, 1, 0]


def test_exact_model_predicts_unseen_seasons():
    from tests.test_exact import simulate as simulate_events

    data, attack = simulate_events()
    model = ex.ExactModel(data)
    model.mode = model.find_mode()
    games = pd.DataFrame([dict(team=f"T{i}", opponent="T0", season="2025-2026", date="2025-10-01", is_home=True)
                          for i in (0, 5)])
    lineups = pd.concat([pd.DataFrame(dict(match=m, player_name=[f"T{i}P{p}" for p in range(1, 16)],
                                           position=range(1, 16))) for m, i in enumerate((0, 5))])
    rates = model.predict_rates(games, lineups)
    assert rates.shape == (2, 4) and rates[1, 0] > rates[0, 0]


def test_event_forecaster_runs_in_the_backtest_protocol(tmp_path):
    from rugby_ranking.forecast import Forecaster, MatchStore
    from rugby_ranking.forecast.event import EventForecaster

    squad = lambda t: {str(n): {"name": f"{t} Player{n}", "on": [0], "off": []} for n in range(1, 16)}  # noqa: E731
    rng = np.random.default_rng(0)

    def side(team):
        tries = int(rng.poisson(4 if team == "Aces" else 2))
        scores = [dict(type="try", player=f"Player{rng.integers(1, 16)}", value=5) for _ in range(tries)]
        scores += [dict(type="conversion", player="Player10", value=2) for _ in range(rng.binomial(tries, 0.7))]
        scores += [dict(type="penalty", player="Player10", value=3) for _ in range(rng.poisson(2))]
        return dict(team=team, score=sum(s["value"] for s in scores), lineup=squad(team), scores=scores)

    teams = ["Aces", "Bears", "Crows", "Dukes"]
    matches = [dict(date=f"2020-{9 + r:02d}-{1 + 4 * r + i:02d}T15:00:00", home=side(h), away=side(a))
               for r in range(4) for i, (h, a) in enumerate((h, a) for h in teams for a in teams if h != a)]
    (tmp_path / "json").mkdir()
    (tmp_path / "json" / "celtic-2020-2021.json").write_text(json.dumps(matches))
    store = MatchStore.from_data_dir(tmp_path)
    history = store.history("2020-12-01")
    fixtures = store.fixtures("2020-12-01", "2021-01-01")
    forecaster = EventForecaster()
    forecaster.hyper = dict(ex.ExactModel(ex.build_event_data(store._require_dataset())).hyper)
    forecaster.settings = dict(kk.DEFAULTS)
    assert isinstance(forecaster, Forecaster)
    forecaster.fit(history)
    for forecast, fixture in zip(forecaster.predict(fixtures), fixtures.itertuples()):
        assert 0 < forecast.home_win_prob < 1
        if fixture.home_team == "Aces":
            assert forecast.margin > 0
