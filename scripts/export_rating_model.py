"""Export the Kalman rating model's internals for the blog's rating figures.

Replays ``RatingForecaster`` match by match over a Rugby-Data checkout, exactly
as the backtest does (each forecast is made *before* the match is absorbed), and
writes one JSON file with three parts:

* ``teams``    -- per team, one row per match since ``--since``: the rating
                  (mean, sd) just before kickoff (after drift and any new-season
                  turnover) and just after the result was absorbed. Plotting the
                  pre-match sd then the post-match sd gives the saw-tooth: the
                  band widens between matches and snaps tighter after each result.
* ``matches``  -- the fixtures from ``--detail-since`` on, played and upcoming, with
                  the forecast margin ~ N(mu, sd), home/draw/away probabilities,
                  the constant-baseline probabilities, the two ratings and the
                  league home advantage / noise used.
* ``meta``     -- as-of date, config, counts.

    python scripts/export_rating_model.py --data-dir ../Rugby-Data --out ../blog/assets/data/rugby_rating.json

Upcoming fixtures are forecast from the final state, so the only thing standing
between this and a published prediction is when you run it: re-run before each
round and commit the output to start a genuine, time-stamped prediction record.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_strength_series as ess  # noqa: E402
from export_player_careers import INTERNATIONAL, NOT_A_NATION  # noqa: E402

ess._import_light()
from rugby_ranking.forecast.rating import JointRatingForecaster, RatingConfig, RatingForecaster  # noqa: E402
from rugby_ranking.forecast.store import MatchStore, utc  # noqa: E402

MIN_TEAM_MATCHES = 10
DEFAULT_LEAGUES = ("premiership", "top14", "celtic", "super-rugby", "international")


def r(x, n=2):
    return None if x is None else round(float(x), n)


# MatchStore reads single-year files such as ``five-nations-1999.json`` as competition "five", season
# "nations-1999".  These are the words that end up on the wrong side of that split.
SPLIT_SEASON = re.compile(r"^(nations|internationals|cup|championship|qualifiers|league)-(\d{4})$")
# Test competitions that the career exporter's pattern does not name.
OTHER_INTERNATIONAL = re.compile(r"^(pacific-nations-cup|nations-cup|tbilisi-cup|rugby-europe-championship|"
                                 r"americas-rugby-championship|rugby-world-cup-qualifiers)$")
# Country codes some sources use in place of the name.
NATION_NAMES = {"COK": "Cook Islands", "COL": "Colombia", "NOR": "Norway", "PER": "Peru", "SEN": "Senegal",
                "TUN": "Tunisia",
                "ALB": "Albania", "GRE": "Greece", "JAP": "Japan", "MEX": "Mexico"}
NOT_A_TEST_SIDE = NOT_A_NATION | {"New Zealand Māori"}
# National sides are rated relative to the average of these.
TOP_TIER = {"England", "France", "Ireland", "Italy", "Scotland", "Wales", "Argentina", "Australia",
            "New Zealand", "South Africa"}
# A team leaves a league's list once it has not played in it for this long.
SPAN_GAP_DAYS = 500


def is_international(comp: str) -> bool:
    return bool(INTERNATIONAL.search(comp) or OTHER_INTERNATIONAL.search(comp))


def display_comp(comp: str) -> str:
    """All Test competitions are shown together."""
    return "international" if is_international(comp) else comp


def tidy(m: pd.DataFrame) -> pd.DataFrame:
    """Repair split competition names, and give Test matches one season a year.

    The rating regresses a team towards average whenever its season label changes, so Test matches need a
    label that depends on the date alone, not on which competition or file the match came from.
    """
    m = m.copy()
    split = m["season"].astype(str).str.extract(SPLIT_SEASON)
    broken = split[0].notna()
    m.loc[broken, "competition"] = m.loc[broken, "competition"] + "-" + split.loc[broken, 0]
    test = m["competition"].map(is_international)
    year = m["date"].dt.year - (m["date"].dt.month < 8).astype(int)
    by_date = year.astype(str) + "-" + (year + 1).astype(str)
    m.loc[test | broken, "season"] = by_date[test | broken]
    for side in ("home_team", "away_team"):
        m.loc[test, side] = m.loc[test, side].replace(NATION_NAMES)
    return m


def spans(dates: list[str]) -> list[list[str]]:
    """``[first, last]`` date of each unbroken stretch in ``dates``."""
    out: list[list[str]] = []
    for d in sorted(dates):
        if out and (pd.Timestamp(d) - pd.Timestamp(out[-1][1])).days <= SPAN_GAP_DAYS:
            out[-1][1] = d
        else:
            out.append([d, d])
    return out


def run(data_dir: Path, since: str, detail_since: str, horizon_days: int, today: pd.Timestamp,
        leagues: tuple[str, ...] = DEFAULT_LEAGUES) -> dict:
    # World Cup files are excluded by default only because their season labels are split; ``tidy`` repairs them.
    store = MatchStore.from_data_dir(data_dir, exclude_competitions=frozenset())
    m = store.matches
    m = m[~m["home_team"].isin(ess.EXCLUDE) & ~m["away_team"].isin(ess.EXCLUDE)].copy()
    m["home_team"] = m["home_team"].replace(ess.CANON)
    m["away_team"] = m["away_team"].replace(ess.CANON)
    m = tidy(m)
    store.matches = m
    since_t, detail_t = utc(since), utc(detail_since)

    played = m[m["home_score"].notna() & m["away_score"].notna()].sort_values("date", kind="stable")
    clubs, tests = RatingForecaster(), JointRatingForecaster()

    def belief(team, date, season, test):
        """(mean, variance) to show for ``team``."""
        if test:
            mean, sd = tests.relative(team, TOP_TIER)
            return mean, sd ** 2
        return clubs._state_at(team, date, season)

    counts: dict[str, np.ndarray] = defaultdict(lambda: np.ones(3))   # H, D, A (Laplace prior)
    team_rows: dict[str, list] = defaultdict(list)
    team_comps: dict[str, list] = defaultdict(list)
    matches: list[dict] = []

    for row in played.itertuples(index=False):
        test = is_international(row.competition)
        f = tests if test else clubs
        if test:
            for team in (row.home_team, row.away_team):
                tests.advance(team, row.date, row.season)
        mh, vh = belief(row.home_team, row.date, row.season, test)
        ma, va = belief(row.away_team, row.date, row.season, test)
        h, s2 = f._league(row.competition)
        margin = float(row.home_score - row.away_score)
        base = counts[row.competition] / counts[row.competition].sum()

        if row.date >= detail_t:
            fc = f.predict(pd.DataFrame([row._asdict()]))[0]
            matches.append(dict(
                id=row.match_id, date=row.date.strftime("%Y-%m-%d"), comp=display_comp(row.competition), season=row.season,
                home=row.home_team, away=row.away_team,
                mu=r(mh - ma + h), sd=r(fc.margin_sd), h=r(h), noise=r(np.sqrt(s2)),
                mh=r(mh), sh=r(np.sqrt(vh)), ma=r(ma), sa=r(np.sqrt(va)),
                p=[r(fc.home_win_prob, 4), r(fc.draw_prob, 4), r(1 - fc.home_win_prob - fc.draw_prob, 4)],
                pb=[r(x, 4) for x in base],
                hs=int(row.home_score), as_=int(row.away_score),
            ))

        f._update(row)
        mh2, vh2 = belief(row.home_team, row.date, row.season, test)
        ma2, va2 = belief(row.away_team, row.date, row.season, test)
        if row.date >= since_t:
            d = row.date.strftime("%Y-%m-%d")
            team_rows[row.home_team].append([d, r(mh, 1), r(np.sqrt(vh), 1), r(mh2, 1), r(np.sqrt(vh2), 1), row.away_team, int(margin), 1])
            team_rows[row.away_team].append([d, r(ma, 1), r(np.sqrt(va), 1), r(ma2, 1), r(np.sqrt(va2), 1), row.home_team, int(-margin), 0])
            team_comps[row.home_team].append((display_comp(row.competition), d))
            team_comps[row.away_team].append((display_comp(row.competition), d))
        counts[row.competition][0 if margin > 0 else 1 if margin == 0 else 2] += 1

    # upcoming fixtures: forecast from the final state
    up = m[m["home_score"].isna() & (m["date"] >= today) & (m["date"] < today + pd.Timedelta(days=horizon_days))]
    for row in up.sort_values("date", kind="stable").itertuples(index=False):
        test = is_international(row.competition)
        f = tests if test else clubs
        if row.home_team not in f.mean or row.away_team not in f.mean:
            continue
        mh, vh = belief(row.home_team, row.date, row.season, test)
        ma, va = belief(row.away_team, row.date, row.season, test)
        h, s2 = f._league(row.competition)
        fc = f.predict(pd.DataFrame([row._asdict()]))[0]
        base = counts[row.competition] / counts[row.competition].sum()
        matches.append(dict(
            id=row.match_id, date=row.date.strftime("%Y-%m-%d"), comp=display_comp(row.competition), season=row.season,
            home=row.home_team, away=row.away_team,
            mu=r(mh - ma + h), sd=r(fc.margin_sd), h=r(h), noise=r(np.sqrt(s2)),
            mh=r(mh), sh=r(np.sqrt(vh)), ma=r(ma), sa=r(np.sqrt(va)),
            p=[r(fc.home_win_prob, 4), r(fc.draw_prob, 4), r(1 - fc.home_win_prob - fc.draw_prob, 4)],
            pb=[r(x, 4) for x in base], hs=None, as_=None,
        ))

    teams = {}
    for t, rows in team_rows.items():
        dates: dict[str, list[str]] = defaultdict(list)
        for comp, d in team_comps[t]:
            if comp in leagues and not (comp == "international" and (t in NOT_A_TEST_SIDE or t.endswith(" XV"))):
                dates[comp].append(d)
        dates = {c: v for c, v in dates.items() if len(v) >= MIN_TEAM_MATCHES}
        if dates:
            teams[t] = dict(comp=max(dates, key=lambda c: len(dates[c])), leagues={c: spans(v) for c, v in dates.items()},
                            rows=rows)
    # keep only fixtures between kept teams (domestic league games and cup ties among them)
    matches = [x for x in matches if x["home"] in teams and x["away"] in teams
               and (x["comp"] in leagues or x["comp"].startswith("euro-"))]
    for x in matches:
        del x["id"], x["season"]

    cfg = RatingConfig()
    return dict(
        meta=dict(asof=today.strftime("%Y-%m-%d"), since=since, detail_since=detail_since,
                  n_teams=len(teams), n_matches=len(matches), config=cfg.__dict__, international_config=tests.cfg.__dict__,
                  row_fields=["date", "pre_mean", "pre_sd", "post_mean", "post_sd", "opponent", "margin", "home"]),
        teams=teams, matches=matches,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--since", default="1995-08-01", help="start of the per-team rating series")
    ap.add_argument("--detail-since", default="2025-08-01", help="start of the per-match forecast table")
    ap.add_argument("--horizon-days", type=int, default=45, help="how far ahead to forecast unplayed fixtures")
    ap.add_argument("--leagues", nargs="+", default=list(DEFAULT_LEAGUES), help="competitions whose clubs/teams are shown")
    ap.add_argument("--today", default=None, help="as-of date (default: now)")
    a = ap.parse_args()
    today = utc(a.today) if a.today else utc(pd.Timestamp.now(tz="UTC").normalize())
    out = run(a.data_dir, a.since, a.detail_since, a.horizon_days, today, tuple(a.leagues))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{out['meta']['n_teams']} teams, {out['meta']['n_matches']} matches -> {a.out} "
          f"({a.out.stat().st_size / 1024:.0f} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
