"""Fit the event-level model with the exact solver and save it as a checkpoint.

The checkpoint has the layout of a variational one (``trace.nc`` + ``metadata.pkl``), so the
diagnostics and the social cards read it unchanged, plus ``hyper.json``. The dashboard export
forecasts matches from an exact checkpoint with ``forecast.event.EventForecaster``. It covers every season
from ``--start-year``, because the team prior ties the seasons together.

    python -m rugby_ranking.tools.train_exact --data-dir ../Rugby-Data --name weekly-model

The variational fit is still available through ``rugby_ranking.model.inference.ModelFitter``.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from rugby_ranking.model.data import MatchDataset
from rugby_ranking.model.exact import ExactModel, build_event_data
from rugby_ranking.model.inference import InferenceConfig, ModelFitter


def train(data_dir: Path, name: str = "weekly-model", start_year: int = 2011, n_samples: int = 500,
          hyper_file: Path | None = None, cache_dir: Path | None = None) -> Path:
    """Fit on every recorded match in ``data_dir`` and save checkpoint ``name``.

    ``hyper_file`` holds the hyperparameters: they are reused if it exists, else chosen and written.
    """
    dataset = MatchDataset(str(data_dir), fuzzy_match_names=False)
    dataset.load_json_files()
    exact = ExactModel(build_event_data(dataset, start_year))
    hyper = json.loads(hyper_file.read_text()) if hyper_file and hyper_file.exists() else None
    exact.fit(hyper=hyper, optimise=hyper is None, verbose=True)
    if hyper_file and hyper is None:
        hyper_file.write_text(json.dumps(exact.hyper, indent=1))
    model, trace = exact.sample(n_samples)
    config = InferenceConfig(cache_dir=cache_dir) if cache_dir else InferenceConfig()
    fitter = ModelFitter(model, config=config)
    fitter.trace = trace
    fitter._fit_method, fitter._last_fit_time = "exact", datetime.now()
    path = fitter.save(name)
    (path / "hyper.json").write_text(json.dumps(exact.hyper, indent=1))     # reused for forecasts
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="directory of match JSON")
    ap.add_argument("--name", default="weekly-model")
    ap.add_argument("--start-year", type=int, default=2011)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--hyper-file", type=Path, help="JSON of hyperparameters to reuse or write")
    args = ap.parse_args()
    train(args.data_dir, args.name, args.start_year, args.samples, args.hyper_file)


if __name__ == "__main__":
    main()
