"""``Forecaster`` adapters for the exact event-level model and the score-only model.

Both predict a score distribution by simulation, so they can be compared with the
rating model on win probability as well as margin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rugby_ranking.forecast.base import Forecast, History

N_SIM = 40000


def _forecast(home: np.ndarray, away: np.ndarray) -> Forecast:
    """Summaries of simulated scores."""
    margin = home - away
    interval = lambda x: tuple(float(v) for v in np.quantile(x, (0.05, 0.95)))  # noqa: E731
    return Forecast(home_mean=float(home.mean()), away_mean=float(away.mean()),
                    home_win_prob=float((margin > 0).mean()), draw_prob=float((margin == 0).mean()),
                    margin_sd=float(margin.std()), home_interval=interval(home), away_interval=interval(away))


class EventForecaster:
    """Tries from ``model.exact`` and kicks from ``model.kicking``, at the posterior mode.

    Hyperparameters are chosen at the first origin and then reused. ``lineups="named"`` uses
    each fixture's own team sheet; ``"previous"`` the side's last one before the origin, which
    is what is available for a forecast made before teams are announced.
    """

    def __init__(self, lineups: str = "named", name: str = "event", seed: int = 0):
        if lineups not in ("named", "previous"):
            raise ValueError("lineups must be 'named' or 'previous'")
        self.lineups, self.name, self.seed = lineups, name, seed
        self.hyper: dict[str, float] | None = None
        self.settings: dict[str, float] | None = None
        self._data = None
        self._fitted_at: pd.Timestamp | None = None

    def _load(self, history: History):
        if self._data is None:
            from rugby_ranking.model.exact import build_event_data
            from rugby_ranking.model.kicking import build_kicking_data

            dataset = history.store._require_dataset()
            events = build_event_data(dataset)
            self._data = events, build_kicking_data(dataset, events.rows)
        return self._data

    def fit(self, history: History) -> None:
        from rugby_ranking.model import exact as ex
        from rugby_ranking.model.kicking import KickingModel

        if history.as_of == self._fitted_at:
            return
        events, kicking = self._load(history)
        train = (pd.to_datetime(events.rows["date"], utc=True) < history.as_of).to_numpy()
        keep = np.nonzero(train)[0]
        position = np.full(len(train), -1)
        position[keep] = np.arange(len(keep))
        groups = [(k, position[ix]) for k, ix in events.groups if train[ix[0]]]
        data = ex.EventData(events.rows.iloc[keep].reset_index(drop=True), events.counts[:, keep], groups)
        self.model = ex.ExactModel(data).fit(hyper=self.hyper, optimise=self.hyper is None)
        self.kicks = KickingModel(kicking, self.settings).fit(before=history.as_of, tune=self.settings is None)
        self.hyper, self.settings = self.model.hyper, self.kicks.settings
        self._fitted_at = history.as_of

    def predict(self, fixtures: pd.DataFrame) -> list[Forecast | None]:
        return [None if x is None else _forecast(*x) for x in self.simulate(fixtures)]

    def predict_matches(self, fixtures: pd.DataFrame) -> list:
        """``MatchPrediction`` objects, as the dashboard export and prediction archive use."""
        from rugby_ranking.model.predictions import MatchPrediction, ScorePrediction

        def side(team, x):
            lo, median, hi = np.quantile(x, (0.05, 0.5, 0.95))
            return ScorePrediction(team, float(x.mean()), float(x.std()), float(median), float(lo), float(hi))

        out = []
        for fixture, scores in zip(fixtures.itertuples(index=False), self.simulate(fixtures)):
            if scores is None:
                out.append(None)
                continue
            home, away = scores
            margin = home - away
            out.append(MatchPrediction(
                home=side(fixture.home_team, home), away=side(fixture.away_team, away),
                home_win_prob=float((margin > 0).mean()), away_win_prob=float((margin < 0).mean()),
                draw_prob=float((margin == 0).mean()), predicted_margin=float(margin.mean()),
                margin_std=float(margin.std())))
        return out

    def simulate(self, fixtures: pd.DataFrame, n_sim: int = N_SIM, tries: bool = False) -> list:
        """Simulated ``(home, away)`` scores for each fixture, or with ``tries``
        ``(home, away, home tries, away tries)``; draw ``i`` of each belongs to one match."""
        events, kicking = self._data
        rows, tm = kicking.rows, kicking.team_matches
        if self.lineups == "named":
            index = {(r.match_id, r.team): j for j, r in enumerate(tm.itertuples())}
        else:
            before = tm[pd.to_datetime(tm["date"], utc=True) < self._fitted_at]
            latest = before.assign(when=pd.to_datetime(before["date"], utc=True)).sort_values("when")
            index = {team: int(j) for j, team in zip(latest.index, latest["team"])}
        sides = []                                   # (fixture row, lineup's team-match, is home)
        for i, f in enumerate(fixtures.itertuples(index=False)):
            keys = ([(f.match_id, f.home_team), (f.match_id, f.away_team)] if self.lineups == "named"
                    else [f.home_team, f.away_team])
            if all(k in index for k in keys):
                sides += [(i, index[keys[0]], True), (i, index[keys[1]], False)]
        out: list = [None] * len(fixtures)
        if not sides:
            return out
        games = []
        for i, _, home in sides:
            f = fixtures.iloc[i]
            games.append(dict(team=f["home_team" if home else "away_team"],
                              opponent=f["away_team" if home else "home_team"], season=f["season"],
                              competition=f["competition"], date=f["date"], is_home=home))
        games = pd.DataFrame(games)
        by_match = dict(tuple(rows.groupby("match")[["player_name", "position"]]))
        lineups = pd.concat([by_match[j].assign(match=n) for n, (_, j, _) in enumerate(sides)])
        lineups = lineups[lineups["position"].isin(self.model.positions)]
        rates = self.model.predict_rates(games, lineups)
        kick = self.kicks.predict(games, lineups)

        rng = np.random.default_rng(self.seed)
        size = (len(sides), n_sim)
        scored = rng.poisson(rates[:, 0][:, None], size)
        awarded = rng.binomial(scored, self.kicks.penalty_try_share)      # penalty tries: 7, no kick
        made = rng.binomial(scored - awarded, kick["conversion_prob"].to_numpy()[:, None])
        penalties = rng.poisson(kick["penalty_rate"].to_numpy()[:, None], size)
        drops = rng.poisson(self.kicks.drop_goal_rate, size)
        score = 5 * scored + 2 * (awarded + made) + 3 * (penalties + drops)
        for n in range(0, len(sides), 2):
            out[sides[n][0]] = ((score[n], score[n + 1], scored[n], scored[n + 1]) if tries
                                else (score[n], score[n + 1]))
        return out


class ScoreOnlyForecaster:
    """``model.score_only`` refitted at each origin (variational inference)."""

    def __init__(self, competitions=None, name: str = "score_only", seed: int = 0):
        self.competitions, self.name, self.seed = competitions, name, seed
        self._fitted_at: pd.Timestamp | None = None

    def fit(self, history: History) -> None:
        from rugby_ranking.model import score_only as so

        if history.as_of == self._fitted_at:
            return
        matches = history.matches
        if self.competitions:
            matches = matches[matches["competition"].isin(self.competitions)]
        data = so.prepare(matches)
        cfg = so.ScoreOnlyConfig()
        _, post = so.fit(so.build(data, cfg), cfg, n_samples=1000)
        flat = lambda v: post.posterior[v].stack(s=("chain", "draw")).transpose("s", ...).values  # noqa: E731
        self.strength, self.base, self.home, self.alpha = (flat(v) for v in ("strength", "base", "home", "log_alpha"))
        self.teams = {e: i for i, e in enumerate(data["ents"])}
        self.comps = {c: i for i, c in enumerate(data["comps"])}
        self._fitted_at = history.as_of

    def predict(self, fixtures: pd.DataFrame) -> list[Forecast | None]:
        rng = np.random.default_rng(self.seed)
        out: list[Forecast | None] = []
        for r in fixtures.itertuples(index=False):
            c = self.comps.get(r.competition)
            if c is None:
                out.append(None)
                continue
            d = rng.integers(0, len(self.base), N_SIM)
            h, a = self.teams.get((r.competition, r.home_team)), self.teams.get((r.competition, r.away_team))
            of = lambda e, k: 0.0 if e is None else self.strength[d, k, e, -1]  # noqa: E731
            alpha = np.exp(self.alpha[d, c])
            scores = []
            for mu in (np.exp(self.base[d, c] + self.home[d, c] + of(h, 0) - of(a, 1)),
                       np.exp(self.base[d, c] + of(a, 0) - of(h, 1))):
                scores.append(rng.poisson(rng.gamma(alpha, mu / alpha)))
            out.append(_forecast(*scores))
        return out
