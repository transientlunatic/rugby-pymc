"""Render cards for real fixtures from a Rugby-Data checkout.

    python examples/social/make_real.py ../Rugby-Data/json out/ [match_id ...]
"""
import sys
from pathlib import Path

from rugby_ranking.social import evaluation_card, gameday_card, gameday_set, svg_to_png
from rugby_ranking.social.data import SocialData

data_dir, out = sys.argv[1], Path(sys.argv[2])
import os
sd = SocialData(data_dir, checkpoint_dir=os.environ.get("RUGBY_CHECKPOINT"))
ids = sys.argv[3:]
if not ids:
    played, todo = sd.league[sd.league.home_score.notna()], sd.league[sd.league.home_score.isna()]
    ids = [todo.iloc[0].match_id, played.iloc[-1].match_id]
for mid in ids:
    d = sd.match_card(mid)
    fn, name = (evaluation_card, "evaluation") if d.result else (gameday_card, "gameday")
    for theme in ("light", "dark"):
        h = 1350 if d.result else 2760
        print(svg_to_png(fn(d, theme), out / f"{name}-{mid}-{theme}.png", 1080, h))
        if not d.result:  # Bluesky: one post, four square images
            for part, svg in gameday_set(d, theme):
                print(svg_to_png(svg, out / f"bluesky-{mid}-{part}-{theme}.png", 1080, 1080))

# League-wide weekly set: review + table for the latest round, preview for the next
from rugby_ranking.social import round_preview_card, round_review_card, table_card

last = sd.latest_round()
tbl = sd.table(last)
note = f" Try bonus inferred for {len(sd.estimated_bonus)} matches with no scoring data." if sd.estimated_bonus else ""
for theme in ("light", "dark"):
    print(svg_to_png(round_review_card(sd.round_rows(last), f"Round {last}", "URC", theme), out / f"round-review-{theme}.png", 1080, 1350))
    print(svg_to_png(table_card(tbl, f"Round {last}", "URC", theme, note), out / f"table-{theme}.png", 1080, 1350))
    print(svg_to_png(round_preview_card(sd.round_rows(last + 1), f"Round {last + 1}", "URC", theme), out / f"round-preview-{theme}.png", 1080, 1350))
