"""Batch-render social cards for the matches in a date window.

    rugby-ranking social gameday --days 7 --out cards/
    rugby-ranking social bluesky --days 3 --theme light --competition celtic --season 2026-2027
    rugby-ranking social evaluation --days 2          # the last two days' results
    rugby-ranking social round                        # review + table for the latest round, preview for the next

``round`` is per round, not per match, so ``--days`` doesn't apply: it renders the review and the
league table after the latest played round (or ``--round N``) and the preview of the round after.

Upcoming kinds look forward ``--days`` from today, ``evaluation`` looks back. Each match gets
files named ``<date>_<home>-v-<away>_<kind>[...]-<theme>.png``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

KINDS = {
    # kind: (size, uses played matches)
    "prediction": ((1080, 1350), False),
    "landscape": ((1200, 675), False),
    "stats": ((1080, 1350), False),
    "strength": ((1080, 1350), False),
    "gameday": ((1080, 2760), False),
    "bluesky": ((1080, 1080), False),
    "evaluation": ((1080, 1350), True),
}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def window(sd, days: int, today=None, played: bool = False) -> pd.DataFrame:
    """League fixtures in the next ``days`` days (or, for results, the last ``days`` days), oldest first."""
    from rugby_ranking.forecast.store import utc

    now = utc(today) if today is not None else pd.Timestamp.now(tz="UTC")
    lo, hi = (now - pd.Timedelta(days=days), now) if played else (now.normalize(), now.normalize() + pd.Timedelta(days=days + 1))
    lg = sd.league
    sel = lg[(lg["date"] >= lo) & (lg["date"] < hi) & (lg["home_score"].notna() == played)]
    return sel.sort_values("date")


def run_round(sd, out, themes, rnd=None, quiet=False) -> list[Path]:
    from rugby_ranking.social import round_preview_card, round_review_card, svg_to_png, table_card

    comp = "URC" if sd.competition == "celtic" else sd.competition.upper()
    last = rnd if rnd is not None else sd.latest_round()
    rows_last, rows_next = sd.round_rows(last), sd.round_rows(last + 1)
    table = sd.table(last)
    note = f" Try bonus inferred for {len(sd.estimated_bonus)} matches with no scoring data." if sd.estimated_bonus else ""
    written = []
    for theme in themes:
        for name, svg in (("review", round_review_card(rows_last, f"Round {last}", comp, theme)),
                          ("table", table_card(table, f"Round {last}", comp, theme, note)),
                          ("preview", round_preview_card(rows_next, f"Round {last + 1}", comp, theme)) if rows_next else (None, None)):
            if name:
                rr = last + 1 if name == "preview" else last
                written.append(svg_to_png(svg, out / f"{sd.competition}-{sd.season}_round-{rr:02d}_{name}-{theme}.png", 1080, 1350))
                if not quiet:
                    print(f"round {rr}: {name} ({theme})")
    return written


def run(data_dir, kind: str, days: int = 7, out="social-cards", themes=("light", "dark"), competition="celtic",
        season="2026-2027", checkpoint=None, today=None, quiet=False, round_no=None) -> list[Path]:
    from rugby_ranking.social import (
        evaluation_card, gameday_card, gameday_set, prediction_card, prediction_card_landscape, stats_card,
        strength_card, svg_to_png,
    )
    from rugby_ranking.social.data import SocialData, display_name

    if kind not in KINDS and kind != "round":
        raise SystemExit(f"unknown kind {kind!r}; choose from {', '.join([*KINDS, 'round'])}")
    if kind == "round":
        sd = SocialData(data_dir, competition=competition, season=season, checkpoint_dir=checkpoint)
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        return run_round(sd, out, themes, round_no, quiet)
    (w, h), played = KINDS[kind]
    cards = {"prediction": prediction_card, "landscape": prediction_card_landscape, "stats": stats_card,
             "strength": strength_card, "gameday": gameday_card, "evaluation": evaluation_card}
    sd = SocialData(data_dir, competition=competition, season=season, checkpoint_dir=checkpoint)
    fixtures = window(sd, days, today, played)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if fixtures.empty and not quiet:
        print(f"No {'results' if played else 'fixtures'} in the {'last' if played else 'next'} {days} days.")
    for _, row in fixtures.iterrows():
        d = sd.match_card(row["match_id"])
        base = f"{row['date']:%Y-%m-%d}_{slug(display_name(row['home_team']))}-v-{slug(display_name(row['away_team']))}"
        for theme in themes:
            if kind == "bluesky":
                for part, svg in gameday_set(d, theme):
                    written.append(svg_to_png(svg, out / f"{base}_bluesky-{part}-{theme}.png", w, h))
            else:
                written.append(svg_to_png(cards[kind](d, theme), out / f"{base}_{kind}-{theme}.png", w, h))
        if not quiet:
            print(f"{base}: {kind}")
    return written
