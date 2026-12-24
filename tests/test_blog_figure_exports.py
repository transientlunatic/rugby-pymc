import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_blog_figures import survival  # noqa: E402
from export_player_careers import unattributed_conversions  # noqa: E402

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
