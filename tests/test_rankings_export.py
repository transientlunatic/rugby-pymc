import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from export_rankings import rankings  # noqa: E402
from rugby_ranking.forecast.store import utc  # noqa: E402


def test_pairwise_probabilities_and_order(tmp_path):
    (tmp_path / "json").mkdir()
    teams = ["Wales", "England", "France"]
    matches = [dict(date=f"2025-{month:02d}-01T15:00:00", home=dict(team=h, score=hs), away=dict(team=a, score=as_))
               for month in range(1, 13) for (h, a, hs, as_) in
               [(teams[month % 3], teams[(month + 1) % 3], 20 + month % 3, 18)]]
    matches += [dict(date=f"2024-{month:02d}-01T15:00:00", home=dict(team="France", score=40),
                     away=dict(team=t, score=3)) for month, t in zip(range(1, 13), teams[:2] * 6)]
    (tmp_path / "json" / "six-nations-2025-2026.json").write_text(json.dumps(matches))
    out = rankings(tmp_path, utc("2026-01-01"), samples=2000)

    ratings = [t["rating"] for t in out["teams"]]
    assert out["teams"][0]["team"] == "France" and ratings == sorted(ratings, reverse=True)
    p = out["stronger"]
    for i in range(3):
        for j in range(3):
            assert abs(p[i][j] + p[j][i] - 1) < 1e-3
            if i < j:
                assert p[i][j] >= 0.5
    assert abs(sum(t["p_first"] for t in out["teams"]) - 1) < 1e-2
