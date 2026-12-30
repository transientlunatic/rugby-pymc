import json
from datetime import datetime
from types import SimpleNamespace

from rugby_ranking.tools.export_dashboard_data import export_player_profiles


def test_tries_counted_whatever_the_case_and_scorer_form(tmp_path):
    match = SimpleNamespace(
        season="2020-2021", is_played=True, date=datetime(2020, 9, 1),
        home_team="Exeter Chiefs", away_team="Bath Rugby",
        home_lineup={"8": {"name": "Sam Simmonds"}}, away_lineup={},
        home_scores=[{"type": "try", "player": "S Simmonds"},
                     {"type": "Try", "player": "Sam Simmonds"}],
        away_scores=[],
    )
    export_player_profiles(SimpleNamespace(matches=[match]), [], ["2020-2021"], tmp_path)

    [player] = json.loads((tmp_path / "players.json").read_text())
    assert player["tries_scored"] == 2
