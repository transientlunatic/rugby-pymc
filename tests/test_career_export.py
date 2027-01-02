import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_player_careers import INTERNATIONAL  # noqa: E402


@pytest.mark.parametrize("comp", ["pacific-nations-cup", "nations-cup", "tbilisi-cup", "rugby-europe-championship",
                                  "americas-rugby-championship", "rugby-world-cup-qualifiers", "six-nations"])
def test_test_competitions_are_international(comp):
    assert INTERNATIONAL.search(comp)


@pytest.mark.parametrize("comp", ["celtic", "major-league-rugby", "currie-cup", "euro-challenge",
                                  "scottish-inter-district", "irish-interprovincial"])
def test_club_competitions_are_not(comp):
    assert not INTERNATIONAL.search(comp)
