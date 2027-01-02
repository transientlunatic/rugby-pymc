"""Unit tests for rugby_ranking.model.data module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import json
import tempfile

from rugby_ranking.model.data import MatchDataset, normalize_team_name, parse_file_stem


class TestNormalizeTeamName:
    """Test team name normalization."""

    def test_names_pass_through(self):
        """Canonical names are made in the data repo (Rugby-Data's
        rugby/team_names.py), so the loader does not rewrite them."""
        assert normalize_team_name("Leinster Rugby") == "Leinster Rugby"
        assert normalize_team_name("Some Unlisted Team") == "Some Unlisted Team"

    def test_strip_whitespace(self):
        """Test whitespace handling."""
        assert normalize_team_name("  Leinster Rugby  ") == "Leinster Rugby"
        assert normalize_team_name("  Some Unlisted Team  ") == "Some Unlisted Team"

    def test_accent_removal(self):
        """Test accent handling."""
        result = normalize_team_name("Côte d'Ivoire")
        assert "Cote" in result or "Côte" in result


class TestMatchDataset:
    """Test MatchDataset loading and processing."""

    @pytest.fixture
    def temp_json_dir(self):
        """Create temporary directory with sample JSON files.

        Matches MatchDataset's real LIST format (see
        MatchDataset._load_list_format's docstring / real files under
        Rugby-Data/json): each match has "home"/"away" dicts with
        "team", "score", "lineup" (jersey number -> player dict with
        on/off/reds/yellows), and "scores" (a list of scoring events).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create sample LIST format JSON
            list_data = [
                {
                    "home": {
                        "team": "Leinster",
                        "score": 20,
                        "lineup": {
                            "1": {"name": "Player 1", "on": [0], "off": [], "reds": [], "yellows": []},
                            "2": {"name": "Player 2", "on": [0], "off": [], "reds": [], "yellows": []},
                        },
                        "scores": [
                            {"minute": 10, "type": "Try", "player": "Player 1", "value": 5},
                            {"minute": 12, "type": "Conversion", "player": "Player 2", "value": 2},
                            {"minute": 30, "type": "Penalty", "player": "Player 2", "value": 3},
                            {"minute": 60, "type": "Penalty", "player": "Player 2", "value": 3},
                        ],
                    },
                    "away": {
                        "team": "Munster",
                        "score": 15,
                        "lineup": {
                            "1": {"name": "Player 3", "on": [0], "off": [], "reds": [], "yellows": []},
                            "2": {"name": "Player 4", "on": [0], "off": [], "reds": [], "yellows": []},
                        },
                        "scores": [
                            {"minute": 20, "type": "Try", "player": "Player 3", "value": 5},
                            {"minute": 40, "type": "Penalty", "player": "Player 4", "value": 3},
                        ],
                    },
                    "date": "2023-01-15T15:00:00.000Z",
                    "stadium": "Aviva Stadium",
                }
            ]

            json_path = Path(tmpdir) / "premiership-2023-2024.json"
            with open(json_path, "w") as f:
                json.dump(list_data, f)

            yield tmpdir

    def test_initialization(self):
        """Test dataset initialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = MatchDataset(Path(tmpdir))
            assert dataset.data_dir == Path(tmpdir)

    def test_load_json_files(self, temp_json_dir):
        """Test loading JSON files."""
        dataset = MatchDataset(Path(temp_json_dir))
        dataset.load_json_files()

        assert len(dataset.matches) > 0

    def test_to_dataframe(self, temp_json_dir):
        """Test conversion to DataFrame."""
        dataset = MatchDataset(Path(temp_json_dir))
        dataset.load_json_files()
        df = dataset.to_dataframe(played_only=True)
        
        # Check DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert 'player_name' in df.columns
        assert 'team' in df.columns
        assert 'tries' in df.columns

    def test_dataframe_index_columns(self, temp_json_dir):
        """Test that DataFrame has required columns."""
        dataset = MatchDataset(Path(temp_json_dir))
        dataset.load_json_files()
        df = dataset.to_dataframe()
        
        required_cols = {
            'player_name', 'team', 'opponent', 'date', 'position',
            'minutes_played', 'season', 'tries', 'penalties', 'conversions'
        }
        assert required_cols.issubset(set(df.columns))

    def test_data_types(self, temp_json_dir):
        """Test that DataFrame has correct data types."""
        dataset = MatchDataset(Path(temp_json_dir))
        dataset.load_json_files()
        df = dataset.to_dataframe()
        
        assert pd.api.types.is_datetime64_any_dtype(df['date'])
        assert pd.api.types.is_integer_dtype(df['position'])
        assert pd.api.types.is_numeric_dtype(df['tries'])


class TestUnparseableDateFallback:
    """A handful of real source files contain the literal string "NaT"
    (a leaked pandas not-a-time repr) instead of a real date for isolated
    matches. Falling back to datetime.now() for those silently makes an
    old match look like it just happened, which corrupts every
    "most recent season" calculation downstream (e.g. export_dashboard_data's
    training-data slice). The fallback must use another date from the same
    file instead, never "now".
    """

    def _minimal_match(self, home_score=20, away_score=15):
        return {
            "home": {"team": "Leinster", "score": home_score, "lineup": {}, "scores": []},
            "away": {"team": "Munster", "score": away_score, "lineup": {}, "scores": []},
        }

    def test_list_format_bad_date_uses_median_not_now(self):
        from datetime import datetime, timezone

        earliest = datetime(2020, 10, 1, 15, 0, 0, tzinfo=timezone.utc)
        latest = datetime(2020, 12, 1, 15, 0, 0, tzinfo=timezone.utc)
        list_data = [
            {**self._minimal_match(), "date": earliest.isoformat().replace("+00:00", ".000Z")},
            {**self._minimal_match(), "date": "NaT"},
            {**self._minimal_match(), "date": latest.isoformat().replace("+00:00", ".000Z")},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "premiership-2020-2021.json"
            with open(json_path, "w") as f:
                json.dump(list_data, f)

            dataset = MatchDataset(Path(tmpdir))
            dataset.load_json_files()

            dates = sorted(m.date for m in dataset.matches)
            assert dates == [earliest, latest, latest]
            # The fallback (median of the two valid dates) must land within
            # the file's real date range, not at "now" (years after 2020).
            for d in dates:
                assert earliest <= d <= latest

    def test_dict_format_bad_date_uses_median_not_now(self):
        from datetime import datetime, timezone

        earliest = datetime(2020, 10, 1, 15, 0, 0, tzinfo=timezone.utc)
        latest = datetime(2020, 12, 1, 15, 0, 0, tzinfo=timezone.utc)
        dict_data = {
            "home": {"0": self._minimal_match()["home"], "1": self._minimal_match()["home"], "2": self._minimal_match()["home"]},
            "away": {"0": self._minimal_match()["away"], "1": self._minimal_match()["away"], "2": self._minimal_match()["away"]},
            "date": {
                "0": earliest.isoformat().replace("+00:00", ".000Z"),
                "1": "NaT",
                "2": latest.isoformat().replace("+00:00", ".000Z"),
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "celtic-2020-2021.json"
            with open(json_path, "w") as f:
                json.dump(dict_data, f)

            dataset = MatchDataset(Path(tmpdir))
            dataset.load_json_files()

            dates = sorted(m.date for m in dataset.matches)
            assert dates == [earliest, latest, latest]
            for d in dates:
                assert earliest <= d <= latest

    def test_list_format_all_dates_bad_uses_season_not_now(self):
        """When a whole file has no parseable dates, fall back to a
        season-derived date, never datetime.now() -- reproduces the
        Copilot-flagged gap where the median-fallback path itself had no
        valid dates to fall back on."""
        from datetime import datetime, timezone

        list_data = [
            {**self._minimal_match(), "date": "NaT"},
            {**self._minimal_match(), "date": ""},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "premiership-2020-2021.json"
            with open(json_path, "w") as f:
                json.dump(list_data, f)

            dataset = MatchDataset(Path(tmpdir))
            dataset.load_json_files()

            dates = {m.date for m in dataset.matches}
            assert dates == {datetime(2020, 9, 1, tzinfo=timezone.utc)}

    def test_dict_format_all_dates_bad_uses_season_not_now(self):
        from datetime import datetime, timezone

        dict_data = {
            "home": {"0": self._minimal_match()["home"], "1": self._minimal_match()["home"]},
            "away": {"0": self._minimal_match()["away"], "1": self._minimal_match()["away"]},
            "date": {"0": "NaT", "1": ""},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "celtic-2020-2021.json"
            with open(json_path, "w") as f:
                json.dump(dict_data, f)

            dataset = MatchDataset(Path(tmpdir))
            dataset.load_json_files()

            dates = {m.date for m in dataset.matches}
            assert dates == {datetime(2020, 9, 1, tzinfo=timezone.utc)}


class TestDatasetFiltering:
    """Test dataset filtering and processing."""

    @pytest.fixture
    def sample_dataset_df(self):
        """Create sample dataset DataFrame."""
        data = {
            'date': pd.date_range('2023-01-01', periods=100),
            'team': np.random.choice(['Leinster', 'Munster'], 100),
            'opponent': np.random.choice(['Munster', 'Leinster'], 100),
            'player_name': np.random.choice(['A', 'B', 'C'], 100),
            'position': np.random.randint(1, 16, 100),
            'minutes': 80,
            'season': '2023-2024',
            'tries': 0,
            'penalties': 0,
            'conversions': 0,
            'drop_goals': 0,
        }
        return pd.DataFrame(data)

    def test_valid_positions_only(self, sample_dataset_df):
        """Test filtering to valid positions."""
        df = sample_dataset_df
        df_filtered = df[df['position'].between(1, 23)]
        
        # All positions should be valid
        assert df_filtered['position'].min() >= 1
        assert df_filtered['position'].max() <= 23

    def test_null_values(self, sample_dataset_df):
        """Test handling of null values."""
        df = sample_dataset_df.copy()
        df.loc[0, 'player_name'] = None
        
        df_clean = df.dropna(subset=['player_name'])
        
        assert df_clean['player_name'].isna().sum() == 0


def test_single_year_file_names_keep_the_competition_whole():
    assert parse_file_stem("six-nations-2019") == ("six-nations", "2019")
    assert parse_file_stem("rugby-world-cup-qualifiers-2022") == ("rugby-world-cup-qualifiers", "2022")
    assert parse_file_stem("premiership-2021-2022") == ("premiership", "2021-2022")
    assert parse_file_stem("historical-internationals-1871-2020") == ("historical-internationals", "1871-2020")
