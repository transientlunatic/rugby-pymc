import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_player_careers import INTERNATIONAL, is_second_side  # noqa: E402


@pytest.mark.parametrize("comp", ["pacific-nations-cup", "nations-cup", "tbilisi-cup", "rugby-europe-championship",
                                  "americas-rugby-championship", "rugby-world-cup-qualifiers", "six-nations"])
def test_test_competitions_are_international(comp):
    assert INTERNATIONAL.search(comp)


@pytest.mark.parametrize("comp", ["celtic", "major-league-rugby", "currie-cup", "euro-challenge",
                                  "scottish-inter-district", "irish-interprovincial"])
def test_club_competitions_are_not(comp):
    assert not INTERNATIONAL.search(comp)


@pytest.mark.parametrize("team", ["Argentina A", "España XV", "Portugal XV", "Emerging Italy", "All Blacks XV"])
def test_second_sides(team):
    assert is_second_side(team)


@pytest.mark.parametrize("team", ["Leinster A", "Bulls XV", "Currie Cup Select XV", "SRU President's XV", "Scotland"])
def test_not_second_sides(team):
    assert not is_second_side(team)
