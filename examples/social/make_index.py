"""Index of the competition accent colours, rendered as one Kentigern-styled image.

    PYTHONPATH=. python examples/social/make_index.py out/competition-colours.png
"""
import sys
from pathlib import Path

from rugby_ranking.social.cards import ACCENTS, SANS, SERIF, MONO, TOKENS, _frame, _lines, _t
from rugby_ranking.social.render import svg_to_png

NAMES = {"URC": ("URC", "cat-4 indigo"), "PREMIERSHIP": ("Premiership", "cat-6 red"),
         "TOP 14": ("Top 14", "cat-2 blue"), "CHAMPIONS": ("Champions Cup", "cat-1 gold, darkened"),
         "CHALLENGE": ("Challenge Cup", "cat-5 green"), "SUPER": ("Super Rugby", "cat-3 orange, darkened")}


def lum(h):
    r, g, b = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    f = lambda v: v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4
    return .2126 * f(r) + .7152 * f(g) + .0722 * f(b)


def contrast(a, b):
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + .05) / (y + .05)


def index_svg(theme="light"):
    c = TOKENS[theme]
    d = TOKENS["dark"]
    out = _lines(48, 190, "One accent for each league", 68, 76, 28, fill=c["ink"], family=SERIF, style="italic")
    out += _t(48, 330, "A thin band and the title line take the league's colour, so a long thread stays easy to tell apart.", 24, 300, c["muted"])
    out += _t(48, 362, "Hues are Kentigern's categorical series, in order, with two darkened for text.", 24, 300, c["muted"])
    y0 = 430
    out += _t(330, y0, "Light", 22, 300, c["muted"]) + _t(700, y0, "Dark", 22, 300, c["muted"])
    for i, (key, (light, dark)) in enumerate(ACCENTS.items()):
        y = y0 + 40 + i * 130
        name, src = NAMES[key]
        out += _t(48, y + 34, name, 30, 700, c["ink"]) + _t(48, y + 66, src, 20, 300, c["muted"], family=MONO)
        for x, col, ground, label in ((330, light, TOKENS["light"]["surface"], "light"), (700, dark, d["surface"], "dark")):
            out += f'<rect x="{x}" y="{y-14}" width="320" height="100" rx="8" fill="{ground}" stroke="{c["muted"]}" stroke-opacity=".35"/>'
            out += f'<rect x="{x}" y="{y-14}" width="320" height="8" rx="2" fill="{col}"/>'
            out += _t(x + 20, y + 36, key.title() if key != "URC" else "URC", 28, 700, col)
            out += _t(x + 20, y + 68, f"{col}  ·  {contrast(col, ground):.1f}:1", 20, 400, TOKENS[label]["muted"], family=MONO)
    out += _t(48, y + 150, "Contrast is the title text on the card's ground; the title is large text, so 3:1 is the bar.", 20, 300, c["muted"])
    return _frame(1080, y + 230, c, out, "Source: kentigern tokens, cat-1 to cat-6", "Competition colours"), y + 230


if __name__ == "__main__":
    svg, h = index_svg()
    print(svg_to_png(svg, Path(sys.argv[1]), 1080, h))
