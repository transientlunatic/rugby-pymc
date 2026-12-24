"""Render mock-up Instagram cards with made-up numbers.

    python examples/social/make_cards.py out/
"""
import sys
from pathlib import Path

from rugby_ranking.social import FormResult as F, MatchCardData, StatRow, prediction_card, prediction_card_landscape, stats_card, svg_to_png

out = Path(sys.argv[1] if len(sys.argv) > 1 else "social_out")
d = MatchCardData(
    home="Leinster", away="Munster", competition="URC · Round 9", kickoff="Sat 27 Dec · 17:15",
    venue="Aviva Stadium, Dublin", home_mean=29.4, away_mean=19.8, home_win_prob=0.72, draw_prob=0.02,
    margin_sd=13.6, home_colour="#1e5bd6", away_colour="#d8232a",
    home_form=[F("ULS", 31, 17), F("EDI", 24, 13), F("GLA", 19, 22, False), F("BEN", 38, 10), F("SAR", 27, 25, False)],
    away_form=[F("CAR", 22, 15), F("SCA", 12, 20, False), F("OSP", 30, 19), F("CON", 28, 28, False), F("ZEB", 17, 24)],
    meetings=[F("MUN", 24, 17, label="Mar 24"), F("MUN", 19, 26, False, label="Oct 24"), F("MUN", 33, 6, label="Mar 25"),
              F("MUN", 21, 21, False, label="Oct 25"), F("MUN", 28, 13, label="Apr 26")],
    stats=[
        StatRow("Points scored per game", 31.2, 24.5, "{:.1f}"),
        StatRow("Points conceded per game", 15.8, 19.3, "{:.1f}", higher_is_better=False),
        StatRow("Tries per game", 4.3, 3.2, "{:.1f}"),
        StatRow("Wins in the last 5 meetings", 3, 2, "{:.0f}"),
        StatRow("Wins in the last 5 games", 5, 3, "{:.0f}"),
    ],
)
for theme in ("light", "dark"):
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, size in (("prediction", prediction_card, (1080, 1350)), ("stats", stats_card, (1080, 1350)),
                           ("prediction_landscape", prediction_card_landscape, (1200, 675))):
        svg = fn(d, theme)
        (out / f"{name}-{theme}.svg").write_text(svg)
        print(svg_to_png(svg, out / f"{name}-{theme}.png", *size))
