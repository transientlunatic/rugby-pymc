"""Rolling-origin comparison of the event-level, score-only and rating forecasters.

One forecaster group per run, so slow ones can run side by side; then ``--report`` joins them.

    python scripts/compare_forecasters.py --data-dir ../Rugby-Data --models event --step-days 28 --out event28.csv
    python scripts/compare_forecasters.py --report event28.csv score28.csv rating28.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rugby_ranking.backtest import metrics  # noqa: E402
from rugby_ranking.backtest.harness import BacktestConfig, BacktestResult, run_backtest  # noqa: E402
from rugby_ranking.forecast import Forecast, MatchStore, RatingForecaster  # noqa: E402
from rugby_ranking.forecast.event import EventForecaster, ScoreOnlyForecaster  # noqa: E402

LEAGUES = ("celtic", "premiership", "top14", "pro-d2", "championship", "super-rugby")


class _SharedFit(EventForecaster):
    """The team-sheet-unknown variant, reusing the named one's fit."""

    def __init__(self, parent: EventForecaster):
        super().__init__("previous", "event_prev_lineup")
        self.parent = parent

    def fit(self, history):
        self._data, self._fitted_at = self.parent._data, history.as_of
        self.model, self.kicks = self.parent.model, self.parent.kicks


class _DashboardPath(EventForecaster):
    """The exact fit pushed through ``MatchPredictor.predict_teams_only``, which is what the
    dashboard export would do with an exact checkpoint (its kicks, not ``model.kicking``)."""

    def __init__(self):
        super().__init__(name="exact_dashboard")

    def fit(self, history):
        from rugby_ranking.model.predictions import MatchPredictor, estimate_kicking_rates

        super().fit(history)
        model, trace = self.model.sample(500)
        rates = estimate_kicking_rates(history.match_objects())
        self._predictor = MatchPredictor(model, trace, kicking_rates=rates)

    def predict(self, fixtures):
        out = []
        for r in fixtures.itertuples(index=False):
            try:
                out.append(Forecast.from_match_prediction(self._predictor.predict_teams_only(
                    r.home_team, r.away_team, season=r.season, n_samples=500, competition=r.competition)))
            except ValueError:
                out.append(None)
        return out


def calibration_slope(frame: pd.DataFrame) -> tuple[float, float]:
    """Logistic regression of the home win on the forecast log odds (decisive matches).
    Calibrated forecasts have intercept 0 and slope 1."""
    d = frame[frame["home_score"] != frame["away_score"]]
    p = np.clip(d["home_win_prob"] / (1 - d["draw_prob"]), 1e-3, 1 - 1e-3)
    x, y = np.log(p / (1 - p)).to_numpy(), (d["home_score"] > d["away_score"]).to_numpy(float)
    loss = lambda b: np.sum(np.logaddexp(0, b[0] + b[1] * x) - y * (b[0] + b[1] * x))  # noqa: E731
    a, b = minimize(loss, [0.0, 1.0]).x
    return float(a), float(b)


def report(paths: list[str]) -> None:
    frames = []
    for path in paths:
        f = BacktestResult.from_csv(path).frame
        label = Path(path).stem.rsplit("_", 1)[-1]
        frames.append(f.assign(forecaster=f["forecaster"] + "@" + label))
    result = BacktestResult.from_frame(pd.concat(frames, ignore_index=True))
    result = result.with_calibration()
    frame = metrics.common_matches(result.frame)
    summary = metrics.summarise(frame)
    for name in summary.index:
        rows = frame[frame["forecaster"] == name]
        summary.loc[name, "rmse"] = np.sqrt(((rows["home_score"] - rows["away_score"]
                                              - rows["home_mean"] + rows["away_mean"]) ** 2).mean())
        summary.loc[name, ["cal_intercept", "cal_slope"]] = calibration_slope(rows)
    pd.set_option("display.width", 250)
    columns = ["n", "accuracy", "logloss", "brier", "rmse", "margin_bias", "total_bias", "cal_intercept",
               "cal_slope", "margin_z_sd"]
    print(summary[columns].sort_values("logloss").round(4).to_string())
    base = BacktestResult.from_frame(frame)
    names = list(summary.index)
    for name in names:
        if name.startswith("event@"):
            for other in names:
                if other != name and other.endswith(name.split("@")[1]):
                    print(f"\n{name} minus {other}\n",
                          base.compare(name, other, ("logloss", "brier", "sq_margin_err")).round(4).to_string())
            print(f"\ncalibration of {name}\n", base.calibration(name).round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--models", choices=("event", "score", "rating", "deployed", "dashboard"))
    ap.add_argument("--start", default="2022-02-01")
    ap.add_argument("--step-days", type=int, default=28)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", nargs="+")
    args = ap.parse_args()
    if args.report:
        return report(args.report)
    store = MatchStore.from_data_dir(args.data_dir)
    if args.models == "event":
        event = EventForecaster()
        forecasters = [event, _SharedFit(event)]
    elif args.models == "score":
        forecasters = [ScoreOnlyForecaster(competitions=LEAGUES)]
    elif args.models == "deployed":              # what the weekly job trains today, team-only
        from rugby_ranking.forecast.bayes import BayesianForecaster, production_config

        forecasters = [BayesianForecaster(production_config(), vi_iterations=30000, name="deployed")]
    elif args.models == "dashboard":
        forecasters = [_DashboardPath()]
    else:
        forecasters = [RatingForecaster()]
    config = BacktestConfig(start=args.start, step_days=args.step_days, eval_competitions=LEAGUES)
    result = run_backtest(store, forecasters, config, log=lambda m: print(m, flush=True))
    result.frame.to_csv(args.out, index=False)
    print("failures:", result.failures[:5], len(result.failures))


if __name__ == "__main__":
    main()
