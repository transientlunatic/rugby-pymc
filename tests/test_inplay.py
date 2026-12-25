import numpy as np

from rugby_ranking.model import inplay


def _match(home_events, away_events, home_score, away_score):
    return {"home": {"team": "A", "score": home_score, "scores": home_events},
            "away": {"team": "B", "score": away_score, "scores": away_events}}


def _event(minute, kind, value):
    return {"minute": minute, "type": kind, "value": value}


def test_conversion_is_folded_into_its_try():
    events = [_event(79, "Try", 5), _event(81, "Conversion", 2), _event(10, "penalty", 3)]
    plays, converted, tries = inplay._plays(_match(events, [], 10, 0))
    assert plays == [(10, 0, "kick", 3), (79, 0, "try", 7)]
    assert (converted, tries) == (1, 1)


def test_incomplete_events_are_rejected():
    assert inplay._plays(_match([_event(5, "Try", 5)], [], 12, 0)) is None


def test_outcomes_are_symmetric_and_settled_at_full_time():
    coef = {k: np.zeros((1, inplay.N_COEF)) for k in inplay.KINDS}
    coef["try"][:, : inplay.N_MINUTES] = np.log(0.04)
    coef["kick"][:, : inplay.N_MINUTES] = np.log(0.02)
    win, draw = inplay.outcome_tables(coef, np.array([0.7]))
    mid = inplay.MAX_MARGIN
    assert np.isclose(2 * win[0, 0, mid] + draw[0, 0, mid], 1)
    loss = 1 - win[:, 0] - draw[:, 0]
    np.testing.assert_allclose(win[:, 0], loss[:, ::-1], atol=1e-10)
    assert win[inplay.N_MINUTES, 0, mid + 1] == 1 and win[inplay.N_MINUTES, 0, mid] == 0
    assert np.all(np.diff(win[40, 0]) >= -1e-12)
