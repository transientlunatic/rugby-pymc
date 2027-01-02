"""Replay the running record with HAWK (the event-level model) refitted regularly, beside KESTREL.

Both models see the same cleaned matches (the team names, season labels and competitions of
``export_rating_model``) and every forecast uses only matches before its origin. HAWK is refitted
on each match day, or every Monday; KESTREL is updated after every match, or frozen each Monday.

    python scripts/replay_record.py hyper  --data-dir ../Rugby-Data --work replay
    python scripts/replay_record.py hawk   --data-dir ../Rugby-Data --work replay --every week --part 0/2
    python scripts/replay_record.py kestrel --data-dir ../Rugby-Data --work replay
    python scripts/replay_record.py report --data-dir ../Rugby-Data --work replay

HAWK is run twice per origin: with each match's own team sheet (``named``) and with each side's
last one before the origin (``previous``). Hyperparameters are chosen at the start and again each
August, from earlier matches only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import export_rating_model as erm  # noqa: E402
from export_strength_series import CANON, EXCLUDE  # noqa: E402

from rugby_ranking.backtest import metrics  # noqa: E402
from rugby_ranking.forecast.base import History  # noqa: E402
from rugby_ranking.forecast.event import EventForecaster  # noqa: E402
from rugby_ranking.forecast.rating import JointRatingForecaster, RatingForecaster  # noqa: E402
from rugby_ranking.forecast.store import MatchStore, utc  # noqa: E402

START = utc("2022-02-07")                 # a Monday
RECORD = utc("2025-08-01")                # where the blog's running record starts


def load(data_dir: Path) -> MatchStore:
    """The matches as the record sees them, with the same repairs made to the lineup dataset."""
    store = MatchStore.from_data_dir(data_dir, exclude_competitions=frozenset())
    m = store.matches
    m = m[~m["home_team"].isin(EXCLUDE) & ~m["away_team"].isin(EXCLUDE)].copy()
    for side in ("home_team", "away_team"):
        m[side] = m[side].replace(CANON)
    store.matches = erm.tidy(m)
    fixed = {r.match_id: r for r in store.matches.itertuples(index=False)}
    dataset = store._require_dataset()
    dataset.matches = [x for x in dataset.matches if x.match_id in fixed]
    for x in dataset.matches:
        r = fixed[x.match_id]
        x.competition, x.season, x.home_team, x.away_team = r.competition, r.season, r.home_team, r.away_team
    return store


def evaluated(store: MatchStore) -> pd.DataFrame:
    p = store.played
    return p[p["date"] >= START].sort_values("date", kind="stable")


def origins(store: MatchStore, every: str) -> pd.Series:
    """The origin each evaluated match is forecast from, indexed like ``evaluated``."""
    day = evaluated(store)["date"].dt.normalize()
    return day if every == "day" else day - pd.to_timedelta(day.dt.dayofweek, unit="D")


def hyper_dates(store: MatchStore) -> list[pd.Timestamp]:
    last = store.played["date"].max()
    return [START] + [d for y in range(2022, last.year + 1) if (d := utc(f"{y}-08-01")) <= last]


def hyper(store: MatchStore, work: Path, part: int, parts: int) -> None:
    for date in hyper_dates(store)[part::parts]:
        path = work / f"hyper-{date.date()}.json"
        if path.exists():
            continue
        t0, f = time.time(), EventForecaster()
        f.fit(History(date, None, store))
        path.write_text(json.dumps(dict(hyper=f.hyper, settings=f.settings)))
        print(f"{date.date()}: hyperparameters in {time.time() - t0:.0f}s", flush=True)


def squads(store: MatchStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every listed player (shirts 1-23, used or not) and one row per team and match. A match
    with no team sheet gets a sheet of unknown players, who count as average for their shirt."""
    rows = store._require_dataset().to_dataframe(played_only=True)
    rows = rows[rows["position"].between(1, 23)]
    sheets = {k: g[["player_name", "position"]] for k, g in rows.groupby(["match_id", "team"], sort=False)}
    unknown = pd.DataFrame(dict(player_name="?", position=np.arange(1, 24)))
    teams, parts = [], []
    played = store.played
    for team in sorted(set(played["home_team"]) | set(played["away_team"])):
        teams.append(dict(match_id=None, team=team, date=utc("1900-01-01"), sheet=False))
        parts.append(unknown)
    for r in played.itertuples(index=False):
        for team in (r.home_team, r.away_team):
            g = sheets.get((r.match_id, team))
            ok = g is not None and len(g) >= 15
            teams.append(dict(match_id=r.match_id, team=team, date=r.date, sheet=ok))
            parts.append(g if ok else unknown)
    tm = pd.DataFrame(teams)
    lineups = pd.concat([g.assign(match=j) for j, g in enumerate(parts)], ignore_index=True)
    return lineups, tm


def warm_start() -> None:
    """Start each Newton search from the previous origin's mode. The posterior is unchanged (it is
    log concave for a given allocation of shared scores); refits are several times faster."""
    from rugby_ranking.model import exact as ex

    last: dict = {}

    class Warm(ex.ExactModel):
        def _keys(self):
            nodes = list(self.team_seasons)
            return ([(s, p) for s in ("try", "kick") for p in self.players],
                    [(s, k) for s in ("attack", "defence") for k in nodes]
                    + [("alpha", i) for i in range(4)]
                    + [("theta", i, q) for i in range(4) for q in self.positions]
                    + [("home", i) for i in range(4)]
                    + [("comp", i, c) for i in range(4) for c in self.competitions])

        def find_mode(self, hyper=None, start=None, **kw):
            players, others = self._keys()
            if start is None and last:
                guess = self._global_prior(hyper or self.hyper)[1]
                start = SimpleNamespace(
                    players=np.array([last["players"].get(k, 0.0) for k in players]),
                    others=np.array([last["others"].get(k, g) for k, g in zip(others, guess)]))
            mode = super().find_mode(hyper, start=start, **kw)
            last.update(players=dict(zip(players, mode.players)), others=dict(zip(others, mode.others)))
            return mode

    ex.ExactModel = Warm


def subset(sheets: SimpleNamespace, keep: pd.DataFrame) -> SimpleNamespace:
    """Only the sheets in ``keep``: ``simulate`` groups every row it is given, which is slow."""
    rows = sheets.rows[sheets.rows["match"].isin(keep.index)]
    position = pd.Series(np.arange(len(keep)), index=keep.index)     # ``simulate`` counts sheets by position
    return SimpleNamespace(rows=rows.assign(match=position[rows["match"]].to_numpy()),
                           team_matches=keep.reset_index(drop=True))


def hawk(store: MatchStore, work: Path, every: str, part: int, parts: int, since: str) -> None:
    warm_start()
    lineups, tm = squads(store)
    sheets = SimpleNamespace(rows=lineups, team_matches=tm)
    # "previous" must only find real sheets (or the unknown placeholder dated 1900)
    earlier = SimpleNamespace(rows=lineups, team_matches=tm[tm["sheet"] | tm["match_id"].isna()])
    matches, when = evaluated(store), origins(store, every)
    dates = hyper_dates(store)
    f = EventForecaster()
    data = f._load(History(START, None, store))
    out = []
    # consecutive origins in each part, so each fit starts close to the last
    todo = [d for d in sorted(when.unique()) if d >= utc(since).normalize() - pd.Timedelta(days=6)]
    for origin in np.array_split(np.array(todo, dtype=object), parts)[part]:
        t0 = time.time()
        path = work / f"hyper-{max(d for d in dates if d <= max(origin, START)).date()}.json"
        while not path.exists():              # the ``hyper`` task may still be running
            time.sleep(30)
        use = json.loads(path.read_text())
        f.hyper, f.settings, f._data = use["hyper"], use["settings"], data
        f.fit(History(origin, None, store))
        fixtures = matches[when == origin].reset_index(drop=True)
        teams = set(fixtures["home_team"]) | set(fixtures["away_team"])
        before = earlier.team_matches
        latest = (before[before["team"].isin(teams) & (before["date"] < origin)]
                  .sort_values("date", kind="stable").groupby("team").tail(1))
        named = subset(sheets, sheets.team_matches[sheets.team_matches["match_id"].isin(set(fixtures["match_id"]))])
        for variant, source in (("named", named), ("previous", subset(earlier, latest))):
            f.lineups, f._data = variant, (data[0], source)
            for r, fc in zip(fixtures.itertuples(index=False), f.predict(fixtures)):
                out.append(dict(forecaster=f"hawk-{variant}-{every}", origin=origin, match_id=r.match_id,
                                home_win_prob=fc.home_win_prob, draw_prob=fc.draw_prob,
                                home_mean=fc.home_mean, away_mean=fc.away_mean, margin_sd=fc.margin_sd,
                                h_lo=fc.home_interval[0], h_hi=fc.home_interval[1],
                                a_lo=fc.away_interval[0], a_hi=fc.away_interval[1]))
        print(f"{origin.date()} {len(fixtures)} matches {time.time() - t0:.1f}s", flush=True)
        pd.DataFrame(out).to_csv(work / f"hawk-{every}-{part}.csv", index=False)


def kestrel(store: MatchStore, work: Path) -> None:
    played = store.played.sort_values("date", kind="stable")
    test = played["competition"].map(erm.is_international)
    out = []

    def forecast(models, rows, name, origin):
        for r in rows.itertuples(index=False):
            fc = models[erm.is_international(r.competition)].predict(pd.DataFrame([r._asdict()]))[0]
            out.append(dict(forecaster=name, origin=origin, match_id=r.match_id,
                            home_win_prob=fc.home_win_prob, draw_prob=fc.draw_prob,
                            home_mean=fc.home_mean, away_mean=fc.away_mean, margin_sd=fc.margin_sd))

    def absorb(models, r, is_test):
        models[is_test]._update(r)

    models = {False: RatingForecaster(), True: JointRatingForecaster()}
    for r, is_test in zip(played.itertuples(index=False), test):
        if r.date >= START:
            forecast(models, played[played["match_id"] == r.match_id], "kestrel-match", r.date)
        absorb(models, r, is_test)

    models = {False: RatingForecaster(), True: JointRatingForecaster()}
    matches, when = evaluated(store), origins(store, "week")
    pending = list(zip(played.itertuples(index=False), test))
    done = 0
    for origin in sorted(when.unique()):
        while done < len(pending) and pending[done][0].date < origin:
            absorb(models, *pending[done])
            done += 1
        forecast(models, matches[when == origin], "kestrel-week", origin)
    pd.DataFrame(out).to_csv(work / "kestrel.csv", index=False)


def record_ids(data_dir: Path, store: MatchStore) -> set[str]:
    """The matches in the blog's running record, as the exporter selects them."""
    today = store.played["date"].max().normalize() + pd.Timedelta(days=1)
    table = erm.run(data_dir, "1995-08-01", str(RECORD.date()), 0, today)["matches"]
    keys = {(x["date"], x["home"], x["away"]) for x in table if x["hs"] is not None}
    p = store.played
    key = zip(p["date"].dt.strftime("%Y-%m-%d"), p["home_team"], p["away_team"])
    return {i for i, k in zip(p["match_id"], key) if k in keys}


def bayes_bootstrap(diff: pd.Series, week: pd.Series, draws: int = 20000, seed: int = 0) -> tuple:
    """Posterior of the mean paired difference: Bayesian bootstrap over weeks of matches."""
    g = diff.groupby(week.to_numpy()).agg(["sum", "size"]).to_numpy()
    w = np.random.default_rng(seed).exponential(size=(draws, len(g)))
    mean = (w @ g[:, 0]) / (w @ g[:, 1])
    lo, hi = np.quantile(mean, (0.025, 0.975))
    return float(diff.mean()), float(lo), float(hi), float((mean < 0).mean())


def report(data_dir: Path, store: MatchStore, work: Path) -> None:
    files = [work / "kestrel.csv", *sorted(work.glob("hawk-*.csv"))]
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    truth = store.played[["match_id", "date", "competition", "home_team", "away_team", "home_score", "away_score"]]
    frame = frame.merge(truth, on="match_id", validate="many_to_one")
    frame.to_csv(work / "replay.csv", index=False)
    record = record_ids(data_dir, store)
    _, tm = squads(store)
    both = tm[tm["match_id"].notna()].groupby("match_id")["sheet"].all()
    competition = frame.drop_duplicates("match_id").set_index("match_id")["competition"]
    tests = set(competition.index[competition.map(erm.is_international)])
    sets = {
        "all since Feb 2022": set(frame["match_id"]),
        "running record (since Aug 2025)": record,
        "record, club": record - tests,
        "record, internationals": record & tests,
        "all, both team sheets known": set(both[both].index) & set(frame["match_id"]),
    }
    for title, ids in sets.items():
        rows = frame[frame["match_id"].isin(ids)]
        if not ids <= record:                   # match-day refits only cover the record
            rows = rows[~rows["forecaster"].str.match("hawk-.*-day")]
        d = metrics.add_losses(metrics.common_matches(rows))
        table = d.groupby("forecaster")[["correct", "logloss", "brier", "abs_margin_err"]].mean()
        n = d["match_id"].nunique()
        home = (d.drop_duplicates("match_id").eval("home_score > away_score")).mean()
        print(f"\n== {title}: {n} matches, home side won {home:.1%}\n{table.sort_values('logloss').round(4)}")
        wide = d.pivot(index="match_id", columns="forecaster", values="logloss")
        date = d.drop_duplicates("match_id").set_index("match_id").loc[wide.index, "date"]
        week = pd.to_datetime(date, utc=True).dt.strftime("%G-%V")
        for a in [c for c in wide if c.startswith("hawk")]:
            for b in ("kestrel-match", "kestrel-week"):
                mean, lo, hi, p = bayes_bootstrap(wide[a] - wide[b], week)
                print(f"  {a} - {b}: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] P(hawk better)={p:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", choices=("hyper", "hawk", "kestrel", "report"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--every", choices=("day", "week"), default="week")
    ap.add_argument("--since", default=str(START.date()), help="skip HAWK origins before this week")
    ap.add_argument("--part", default="0/1", help="i/n: do every n-th origin, starting at i")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    store = load(a.data_dir)
    if a.task == "hyper":
        hyper(store, a.work, *map(int, a.part.split("/")))
    elif a.task == "hawk":
        hawk(store, a.work, a.every, *map(int, a.part.split("/")), a.since)
    elif a.task == "kestrel":
        kestrel(store, a.work)
    else:
        report(a.data_dir, store, a.work)


if __name__ == "__main__":
    main()
