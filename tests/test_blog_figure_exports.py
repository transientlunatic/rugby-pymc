import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_blog_figures import build_careers, build_trends, continuous_from, survival  # noqa: E402
from export_player_careers import events_reconcile, subs_known, unattributed_conversions  # noqa: E402

LINEUP = {"2": {"name": "Ewan Ashman"}, "10": {"name": "Finn Russell"}, "14": {"name": "Kyle Steyn"}}


def event(kind, player, minute):
    return {"type": kind, "player": player, "minute": minute}


def test_conversions_repeating_try_scorers_are_rejected():
    scores = [event("Try", "Ashman", 45), event("Conversion", "Ashman", 46),
              event("Try", "Steyn", 50), event("Conversion", "Steyn", 51)]
    assert unattributed_conversions(scores, LINEUP)


def test_named_kicker_is_kept():
    scores = [event("Try", "Ashman", 45), event("Conversion", "Russell", 46)]
    assert not unattributed_conversions(scores, LINEUP)


def test_kicker_converting_own_try_is_kept():
    scores = [event("Try", "Russell", 45), event("Conversion", "Russell", 46)]
    assert not unattributed_conversions(scores, LINEUP)


def test_survival_is_non_increasing_with_ordered_intervals():
    rows = survival([(1, False)] * 100 + [(3, False)] * 100 + [(5, True)] * 200)
    means = [r[1] for r in rows]
    assert means == sorted(means, reverse=True)
    assert all(low <= mean <= high for _, mean, low, high, _ in rows)


def match(off, yellows=()):
    player = {"name": "A", "on": [0], "off": off, "yellows": list(yellows)}
    side = {"team": "T", "score": 0, "scores": [], "lineup": {"1": player}}
    return {"date": "2010-10-01", "home": side, "away": side}


def test_lineups_without_substitutions_are_recognised():
    assert not subs_known(match([]))
    assert subs_known(match([60]))


def test_cards_are_left_out_where_few_matches_record_any():
    sparse = [("celtic", match([60], [10]))] * 2 + [("celtic", match([60]))] * 18
    full = [("celtic", match([60], [10]))] * 15 + [("celtic", match([60]))] * 5
    assert build_trends(sparse)[0]["yel"] is None
    assert build_trends(full)[0]["yel"] == 30


def test_coverage_run_bridges_one_missing_season_but_not_two():
    assert continuous_from({2001, 2002, 2005, 2006, 2008}) == 2005
    assert continuous_from(set()) is None


def season_of(comp, year, names):
    lineup = {str(i + 1): {"name": n, "on": [0], "off": [60]} for i, n in enumerate(names)}
    side = {"team": "T", "score": 0, "scores": [], "lineup": lineup}
    return [(comp, {"date": f"{year}-10-01", "home": side, "away": side})] * 3


def test_careers_need_an_observed_debut():
    matches = []
    for year in range(2010, 2020):
        names = ["Old Hand"] + (["New Face"] if year >= 2013 else [])
        matches += season_of("celtic", year, names)
    out = build_careers(matches)
    assert out["starts"] == {"celtic": 2010}
    assert sum(g["n"] for g in out["groups"]) == 1  # "Old Hand" was already there when coverage began


def test_old_penalty_try_and_its_conversion_reconcile():
    scores = [{"type": "Penalty Try", "value": 5, "player": None}, {"type": "Conversion", "value": 2}]
    match = {side: {"score": 7, "scores": scores} for side in ("home", "away")}
    assert events_reconcile(match)
