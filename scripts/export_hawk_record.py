"""Export HAWK's match forecasts for the blog's forecast figure and running record.

Takes the matches (and the baseline and KESTREL probabilities) from ``export_rating_model.py``'s
file and swaps in HAWK's forecasts. Played matches come from ``replay_record.py``'s ``replay.csv``,
so each one was made before the match, with that match's own team sheet. Upcoming fixtures are
forecast by one HAWK fit on everything before ``--today``, with each side's previous team sheet.

    python scripts/export_hawk_record.py --data-dir ../Rugby-Data --replay replay/replay.csv \\
        --hyper replay/hyper-2026-08-01.json --rating ../blog/assets/data/rugby_rating.json \\
        --out ../blog/assets/data/rugby_hawk.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import replay_record as rr  # noqa: E402

from rugby_ranking.forecast.base import History  # noqa: E402
from rugby_ranking.forecast.event import EventForecaster  # noqa: E402
from rugby_ranking.forecast.store import utc  # noqa: E402


def key(date, home: str, away: str) -> tuple[str, str, str]:
    return pd.Timestamp(date).strftime("%Y-%m-%d"), home, away


def summary(home_win: float, draw: float, home_mean: float, away_mean: float, sd: float, sheets: str) -> dict:
    return dict(p=[round(home_win, 4), round(draw, 4), round(1 - home_win - draw, 4)],
                mu=round(home_mean - away_mean, 2), sd=round(sd, 2),
                score=[round(home_mean, 1), round(away_mean, 1)], sheets=sheets)


def played_forecasts(path: Path, variant: str) -> dict:
    d = pd.read_csv(path)
    d = d[d["forecaster"] == variant]
    return {key(r.date, r.home_team, r.away_team):
            summary(r.home_win_prob, r.draw_prob, r.home_mean, r.away_mean, r.margin_sd, "named")
            for r in d.itertuples(index=False)}


def upcoming_forecasts(data_dir: Path, hyper: Path, today: pd.Timestamp, wanted: set) -> dict:
    store = rr.load(data_dir)
    m = store.matches
    fixtures = m[m["home_score"].isna() & (m["date"] >= today)]
    fixtures = fixtures[[key(r.date, r.home_team, r.away_team) in wanted
                         for r in fixtures.itertuples(index=False)]].reset_index(drop=True)
    if not len(fixtures):
        return {}
    use = json.loads(hyper.read_text())
    f = EventForecaster(lineups="previous")
    f.hyper, f.settings = use["hyper"], use["settings"]
    f.fit(History(today, None, store))
    return {key(r.date, r.home_team, r.away_team):
            summary(fc.home_win_prob, fc.draw_prob, fc.home_mean, fc.away_mean, fc.margin_sd, "previous")
            for r, fc in zip(fixtures.itertuples(index=False), f.predict(fixtures)) if fc is not None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--variant", default="hawk-named-week", help="forecaster used for played matches")
    ap.add_argument("--hyper", type=Path, required=True, help="hyperparameters for the upcoming fixtures' fit")
    ap.add_argument("--rating", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rating = json.loads(a.rating.read_text())
    today = utc(rating["meta"]["asof"])
    wanted = {(x["date"], x["home"], x["away"]) for x in rating["matches"] if x["hs"] is None}
    played = played_forecasts(a.replay, a.variant)
    coming = upcoming_forecasts(a.data_dir, a.hyper, today, wanted)

    matches, missing = [], []
    for x in rating["matches"]:
        k = (x["date"], x["home"], x["away"])
        f = (coming if x["hs"] is None else played).get(k)
        if f is None:
            missing.append(k)
            continue
        matches.append(dict(date=x["date"], comp=x["comp"], home=x["home"], away=x["away"],
                            hs=x["hs"], as_=x["as_"], pb=x["pb"], pk=x["p"], **f))
    n_played = sum(x["hs"] is not None for x in matches)
    print(f"{n_played} played and {len(matches) - n_played} upcoming matches; {len(missing)} without a HAWK "
          f"forecast, e.g. {missing[:5]}", file=sys.stderr)
    a.out.write_text(json.dumps(dict(meta=dict(asof=rating["meta"]["asof"]), matches=matches),
                                separators=(",", ":")))


if __name__ == "__main__":
    main()
