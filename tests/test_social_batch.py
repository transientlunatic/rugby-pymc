import pandas as pd

from rugby_ranking.social.batch import slug, window


class _SD:
    league = pd.DataFrame({
        "match_id": ["a", "b", "c", "d"],
        "date": pd.to_datetime(["2026-12-20 15:00", "2026-12-26 15:00", "2026-12-27 19:45", "2027-01-10 15:00"], utc=True),
        "home_score": [20.0, None, None, None],
    })


def test_slug():
    assert slug("Glasgow Warriors") == "glasgow-warriors"


def test_window_upcoming_and_results():
    up = window(_SD, 3, today="2026-12-24")
    assert list(up["match_id"]) == ["b", "c"]
    past = window(_SD, 7, today="2026-12-24", played=True)
    assert list(past["match_id"]) == ["a"]
