"""Render mock-up Instagram cards with made-up numbers.

    python examples/social/make_cards.py out/
"""
import sys
from pathlib import Path

from rugby_ranking.social import FormResult as F, Player, Standout, evaluation_card, gameday_card, StrengthSeries, strength_card, MatchCardData, StatRow, prediction_card, prediction_card_landscape, stats_card, svg_to_png

out = Path(sys.argv[1] if len(sys.argv) > 1 else "social_out")
POS = ["Loosehead", "Hooker", "Tighthead", "Lock", "Lock", "Blindside", "Openside", "Number 8", "Scrum-half", "Fly-half",
       "Left wing", "Inside centre", "Outside centre", "Right wing", "Full-back"]
d = MatchCardData(
    home="Leinster", away="Munster", competition="URC · Round 9", kickoff="Sat 27 Dec · 17:15",
    venue="Aviva Stadium, Dublin", home_mean=29.4, away_mean=19.8, home_win_prob=0.72, draw_prob=0.02,
    margin_sd=13.6, home_colour="#1e5bd6", away_colour="#d8232a",
    home_form=[F("ULS", 31, 17), F("EDI", 24, 13), F("GLA", 19, 22, False), F("BEN", 38, 10), F("SAR", 27, 25, False)],
    away_form=[F("CAR", 22, 15), F("SCA", 12, 20, False), F("OSP", 30, 19), F("CON", 28, 28, False), F("ZEB", 17, 24)],
    meetings=[F("MUN", 24, 17, label="Mar 24"), F("MUN", 19, 26, False, label="Oct 24"), F("MUN", 33, 6, label="Mar 25"),
              F("MUN", 21, 21, False, label="Oct 25"), F("MUN", 28, 13, label="Apr 26")],
    home_strength=StrengthSeries(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        [5.1, 5.6, 6.2, 6.0, 6.9, 7.3, 7.1, 7.6, 8.0, 7.8, 8.2, 8.4], [3.0, 2.8, 2.6, 2.5, 2.4, 2.3, 2.3, 2.2, 2.2, 2.1, 2.1, 2.0]),
    away_strength=StrengthSeries(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        [4.0, 3.8, 4.4, 3.9, 3.5, 3.6, 3.0, 3.3, 2.8, 3.2, 3.0, 3.1], [3.2, 3.0, 2.8, 2.7, 2.6, 2.5, 2.5, 2.4, 2.4, 2.3, 2.3, 2.2]),
    home_lineup=[Player(i + 1, pos, f"{pos} (Leinster)", imp) for i, (pos, imp) in enumerate(zip(POS, [.8, 1.1, .6, .9, .4, 1.3, 1.6, 1.0, 1.4, 2.1, .9, 1.2, 1.5, .7, 1.1]))],
    away_lineup=[Player(i + 1, pos, f"{pos} (Munster)", imp) for i, (pos, imp) in enumerate(zip(POS, [.5, .7, .9, .6, 1.0, .4, .8, 1.1, .2, .9, -.3, .6, .8, 1.0, .3]))],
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
    for name, fn, size in (("prediction", prediction_card, (1080, 1350)), ("stats", stats_card, (1080, 1350)), ("strength", strength_card, (1080, 1350)),
                           ("prediction_landscape", prediction_card_landscape, (1200, 675))):
        svg = fn(d, theme)
        (out / f"{name}-{theme}.svg").write_text(svg)
        print(svg_to_png(svg, out / f"{name}-{theme}.png", *size))

(out / "gameday-light.svg").write_text(gameday_card(d))
print(svg_to_png(gameday_card(d), out / "gameday-light.png", 1080, 2760))
print(svg_to_png(gameday_card(d, "dark"), out / "gameday-dark.png", 1080, 2760))
d.result, d.season_record = (31, 24), (38, 54)
d.standouts = [Standout("Fly-half", "Leinster", "2 tries and 14 points"), Standout("Number 8", "Munster", "18 carries, 11 tackles"), Standout("Full-back", "Leinster", "3 line breaks")]
for th in ("light", "dark"):
    print(svg_to_png(evaluation_card(d, th), out / f"evaluation-{th}.png", 1080, 1350))
