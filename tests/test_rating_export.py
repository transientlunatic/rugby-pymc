import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_rating_model import display_comp, spans, tidy  # noqa: E402
from rugby_ranking.forecast.rating import JointRatingForecaster  # noqa: E402


def frame(rows):
    out = pd.DataFrame(rows, columns=["competition", "season", "date", "home_team", "away_team"])
    out["date"] = pd.to_datetime(out["date"], utc=True)
    return out


def test_single_year_files_are_repaired_and_tests_share_a_season():
    m = tidy(frame([("five", "nations-1999", "1999-02-06", "England", "Scotland"),
                    ("mid-year", "internationals-2018", "2018-06-09", "COL", "Wales"),
                    ("celtic", "2018-2019", "2018-09-01", "Ulster", "Leinster")]))
    assert list(m.competition) == ["five-nations", "mid-year-internationals", "celtic"]
    assert list(m.season) == ["1998-1999", "2017-2018", "2018-2019"]
    assert m.home_team.iloc[1] == "Colombia"
    assert [display_comp(c) for c in m.competition] == ["international", "international", "celtic"]


def test_spans_split_on_long_absences():
    assert spans(["2020-01-01", "2020-12-01", "2024-01-01"]) == [["2020-01-01", "2020-12-01"], ["2024-01-01", "2024-01-01"]]


def test_joint_filter_carries_a_result_to_connected_teams():
    f = JointRatingForecaster()
    rows = frame([("x", "2020-2021", "2020-09-01", "Georgia", "Spain"),
                  ("x", "2020-2021", "2020-10-01", "Italy", "Georgia")])
    rows["home_score"], rows["away_score"] = [30, 60], [10, 0]
    first, second = list(rows.itertuples(index=False))
    f._update(first)
    before = f.mean["Spain"]
    f._update(second)  # Spain did not play, but is tied to Georgia
    assert f.mean["Spain"] < before
    assert f.relative("Italy", {"Italy"}) == (0.0, 0.0)
