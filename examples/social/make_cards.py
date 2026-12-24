"""Render mock-up Instagram cards with made-up numbers.

    python examples/social/make_cards.py out/
"""
import sys
from pathlib import Path

from rugby_ranking.social import MatchCardData, StatRow, margin_card, prediction_card, prediction_card_landscape, stats_card, svg_to_png

out = Path(sys.argv[1] if len(sys.argv) > 1 else "social_out")
d = MatchCardData(
    home="Leinster", away="Munster", competition="URC · Round 9", kickoff="Sat 27 Dec · 17:15",
    venue="Aviva Stadium, Dublin", home_mean=29.4, away_mean=19.8, home_win_prob=0.72, draw_prob=0.02,
    margin_sd=13.6, home_colour="#1e5bd6", away_colour="#d8232a",
    stats=[
        StatRow("Rating (pts vs avg)", 8.4, 3.1, "{:+.1f}"),
        StatRow("Points scored / game", 31.2, 24.5, "{:.1f}"),
        StatRow("Points conceded / game", 15.8, 19.3, "{:.1f}", higher_is_better=False),
        StatRow("Tries / game", 4.3, 3.2, "{:.1f}"),
        StatRow("Last 5 meetings (wins)", 3, 2, "{:.0f}"),
    ],
)
for name, fn in (("prediction", prediction_card), ("margin", margin_card), ("stats", stats_card)):
    svg = fn(d)
    (out).mkdir(parents=True, exist_ok=True)
    (out / f"{name}.svg").write_text(svg)
    print(svg_to_png(svg, out / f"{name}.png"))

svg = prediction_card_landscape(d)  # Bluesky / link-card size
(out / "prediction_landscape.svg").write_text(svg)
print(svg_to_png(svg, out / "prediction_landscape.png", 1200, 675))
