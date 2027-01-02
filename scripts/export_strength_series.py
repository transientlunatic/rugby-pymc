"""Export season-by-season team strengths for the blog's strength chart.

Three models are covered, the ones that carry a per-team strength:

* **Elo**: ``EloRatingSystem`` run chronologically over every played match in a
  Rugby-Data checkout, with (k, home advantage) picked by ``calibrate_elo`` on
  the most recent 3000 matches, as ``EloForecaster`` does, but regressing to the
  mean once a year (see ``elo_season_ends``). We record each team's rating after
  its last match of each season.
* **KESTREL**, the Kalman rating model (``forecast/rating.py``), replayed as in ``export_rating_model.py``.
  We record each club's rating after its last match of each competition-season, relative to the average
  of that competition's clubs, with a 90% interval. It needs only final scores, so it covers every season.
* **Bayesian**: the team-season strength (expected margin against a reference side,
  with a 90% interval) from ``dashboard/data/team_strength_rankings.json``, or from
  ``--bayes-file`` (the output of ``fit_strength_history.py``, which covers more seasons).

Teams and seasons follow ``dashboard/data/league_placings.json`` so the strength
chart lines up with the bump chart of final placings. Output is one JSON file.

    python scripts/export_strength_series.py --data-dir ../Rugby-Data --out strengths.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Same franchise, different name (mirrors Rugby-Data's placings builder).
# Sponsor names (DHL Stormers, Emirates Lions, ...) are no longer needed here:
# Rugby-Data's canonical names are sponsor-free (see rugby/team_names.py there).
CANON = {'Borders': 'Border Reivers', 'Llanelli Scarlets': 'Scarlets',
         'Newport Gwent Dragons': 'Dragons RFC'}
# Non-club fixtures that leak into celtic-2013-2014.json.
EXCLUDE = {'Canada Women', 'France Women', 'Ireland Women'}


def _import_light():
    """Import the forecast/model submodules. If the package ``__init__`` can't
    run (it imports pymc, which Elo doesn't need), register empty parents so
    the pure-pandas submodules still import."""
    try:
        import rugby_ranking.forecast.store  # noqa: F401
        return
    except ModuleNotFoundError as err:
        if err.name != 'pymc' and not str(err.name).startswith('pymc'):
            raise
    for name in [n for n in sys.modules if n.startswith('rugby_ranking')]:
        del sys.modules[name]
    pkg = ROOT / 'rugby_ranking'
    for name, path in (('rugby_ranking', pkg), ('rugby_ranking.model', pkg / 'model'),
                       ('rugby_ranking.forecast', pkg / 'forecast')):
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod


def elo_season_ends(data_dir: Path) -> dict[tuple[str, str, str], float]:
    _import_light()
    from rugby_ranking.forecast.store import MatchStore
    from rugby_ranking.model.elo import EloRatingSystem, calibrate_elo

    m = MatchStore.from_data_dir(data_dir).played.copy()
    m = m[~m['home_team'].isin(EXCLUDE) & ~m['away_team'].isin(EXCLUDE)]
    # one name per franchise, so a club's Elo carries across a sponsor rename
    m['home_team'] = m['home_team'].replace(CANON)
    m['away_team'] = m['away_team'].replace(CANON)
    m = m.sort_values('date', kind='stable').reset_index(drop=True)

    # EloRatingSystem regresses all ratings toward the mean whenever the season
    # label changes between consecutive matches. Pooled over competitions whose
    # seasons overlap, that happens ~1700 times (not once a year) and flattens
    # every rating, so regress once a year instead: the "Elo year" starts on 1 Aug.
    elo_year = m['date'].dt.year - (m['date'].dt.month < 8).astype(int)
    pooled = m.assign(season=elo_year.astype(str))

    tuned = calibrate_elo(pooled.tail(3000))
    print(f'Elo: k={tuned.k}, home advantage={tuned.home_advantage}', file=sys.stderr)
    elo = EloRatingSystem(k=tuned.k, home_advantage=tuned.home_advantage)
    last: dict[tuple[str, str, str], float] = {}
    for r, year in zip(m.itertuples(index=False), pooled['season']):
        elo.update(r.home_team, r.away_team, r.home_score, r.away_score, year)
        for team in (r.home_team, r.away_team):
            last[(CANON.get(team, team), r.season, r.competition)] = elo.ratings[team]
    return last


def kestrel_season_ends(data_dir: Path) -> dict[tuple[str, str, str], dict]:
    """Rating after each club's last match of a competition-season, minus that competition-season's
    average. The interval is the club's own 90% credible interval (the average is treated as known)."""
    _import_light()
    from export_rating_model import is_international, tidy
    from rugby_ranking.forecast.rating import RatingForecaster
    from rugby_ranking.forecast.store import MatchStore

    # World Cups are kept, as in export_rating_model; ``tidy`` repairs their split season labels
    m = MatchStore.from_data_dir(data_dir, exclude_competitions=frozenset()).matches
    m = m[~m['home_team'].isin(EXCLUDE) & ~m['away_team'].isin(EXCLUDE)].copy()
    m['home_team'] = m['home_team'].replace(CANON)
    m['away_team'] = m['away_team'].replace(CANON)
    m = tidy(m)
    m = m[m['home_score'].notna() & m['away_score'].notna() & ~m['competition'].map(is_international)]
    model = RatingForecaster()
    last: dict[tuple[str, str, str], tuple[float, float]] = {}
    for r in m.sort_values('date', kind='stable').itertuples(index=False):
        model._update(r)
        for team in (r.home_team, r.away_team):
            last[(team, r.season, r.competition)] = model.mean[team], model.var[team]
    pools = collections.defaultdict(list)
    for (_, season, comp), (mean, _) in last.items():
        pools[(season, comp)].append(mean)
    out = {}
    for (team, season, comp), (mean, var) in last.items():
        mu = mean - sum(pools[(season, comp)]) / len(pools[(season, comp)])
        half = 1.645 * var ** 0.5
        out[(team, season, comp)] = dict(mean=mu, lo=mu - half, hi=mu + half)
    return out


def add_kestrel(data: list[dict], data_dir: Path) -> None:
    """Set ``kestrel`` on every team-season of an exported strength series, in place."""
    ratings = kestrel_season_ends(data_dir)
    names = {(lg['league'], s['season'], row['short']): row['team']
             for lg in json.load(open(data_dir / 'dashboard/data/league_placings.json'))
             for s in lg['seasons'] for row in s['table']}
    for lg in data:
        for s in lg['seasons']:
            for t in s['teams']:
                c = ratings.get((names.get((lg['league'], s['season'], t['team'])), s['season'], lg['league']))
                t.pop('score', None)
                t['kestrel'] = None if c is None else {k: round(v, 2) for k, v in c.items()}


def bayes_strengths(path: Path, min_matches: int = 0) -> dict[tuple, dict]:
    """Team-season strengths, skipping team-seasons whose estimate rests on fewer than
    ``min_matches`` matches (rows carry ``n_matches`` when written by
    ``fit_strength_history.py``; the dashboard export has no such field)."""
    acc = collections.defaultdict(list)
    for r in json.load(open(path)):
        if r.get('n_matches', min_matches) < min_matches:
            continue
        # rows from fit_strength_history.py may name their competition (a club can play in two leagues)
        acc[(CANON.get(r['team'], r['team']), r['season'], r.get('competition'))].append(r)
    mean = lambda rows, k: sum(x[k] for x in rows) / len(rows)  # noqa: E731
    return {key: dict(mean=mean(rows, 'ref_margin_mean'), lo=mean(rows, 'ref_margin_lower'),
                      hi=mean(rows, 'ref_margin_upper'))
            for key, rows in acc.items()}


def lookup(table: dict, team: str, season: str, league: str):
    return table.get((team, season, league)) or table.get((team, season, None))


def build(data_dir: Path, bayes_file: Path | None = None, min_matches: int = 8) -> list[dict]:
    placings = json.load(open(data_dir / 'dashboard/data/league_placings.json'))
    elo = elo_season_ends(data_dir)
    bayes = bayes_strengths(bayes_file or data_dir / 'dashboard/data/team_strength_rankings.json', min_matches)
    out = []
    for league in placings:
        if league['league'] == 'six-nations':          # national sides: see the rating model instead
            continue
        seasons = []
        for s in league['seasons']:
            teams = []
            for row in s['table']:
                e = elo.get((row['team'], s['season'], league['league']))
                b = lookup(bayes, row['team'], s['season'], league['league'])
                teams.append(dict(team=row['short'], elo=None if e is None else round(e, 1),
                                  bayes=None if b is None else {k: round(v, 2) for k, v in b.items()}))
            seasons.append(dict(season=s['season'], status=s['status'], teams=teams))
        out.append(dict(league=league['league'], label=league['label'], seasons=seasons))
    add_kestrel(out, data_dir)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-dir', type=Path, required=True, help='Rugby-Data checkout')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bayes-file', type=Path,
                    help='team-strength rows (default: the dashboard export; use the output of '
                         'fit_strength_history.py for a longer history)')
    ap.add_argument('--min-matches', type=int, default=8,
                    help='drop Bayesian team-seasons with fewer fitted matches than this')
    args = ap.parse_args()
    data = build(args.data_dir, args.bayes_file, args.min_matches)
    args.out.write_text(json.dumps(data, separators=(',', ':')))
    for lg in data:
        have = sum(1 for s in lg['seasons'] for t in s['teams'] if t['bayes'])
        total = sum(len(s['teams']) for s in lg['seasons'])
        kestrel = sum(1 for s in lg['seasons'] for t in s['teams'] if t['kestrel'])
        print(f"{lg['league']}: {total} team-seasons, HAWK strengths for {have}, KESTREL for {kestrel}", file=sys.stderr)
