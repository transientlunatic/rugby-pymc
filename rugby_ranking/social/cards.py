"""SVG social cards in the Kentigern design language (github.com/transientlunatic/kentigern).

Frame (design-system/social.md): graph-paper ground, ripple tab in the primary
colour hanging from the top-left, serif-italic headline that states the finding,
Lato 300 subtitle, mono source line bottom-left and the site URL bottom-right.
Colours are the Kentigern light/dark tokens; teams may use their own rugby
colours for data. Fonts: Lato, EB Garamond (italic), Source Code Pro.

The audience is not statisticians, so probabilities are shown as odds ("about
3 to 1") and as "out of 100" dots, never as sigma or distributions.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from fractions import Fraction
from html import escape

TOKENS = {
    "light": dict(surface="#f4f2f0", ink="#2c1e10", muted="#6b665f", grid="#bfd7ea", primary="#2d6a7f", draw="#898781"),
    "dark": dict(surface="#0e1521", ink="#f0efec", muted="#a1a69c", grid="#1f3f5c", primary="#5bb8d4", draw="#898781"),
}
SANS = "Lato, sans-serif"
SERIF = "'EB Garamond', serif"
MONO = "'Source Code Pro', monospace"
URL = "daniel-williams.co.uk"


@dataclass
class StatRow:
    label: str  # plain words, e.g. "Points scored per game"
    home: float
    away: float
    fmt: str = "{:.0f}"
    higher_is_better: bool = True


@dataclass
class MatchCardData:
    home: str
    away: str
    competition: str
    kickoff: str
    venue: str = ""
    home_mean: float = 0.0
    away_mean: float = 0.0
    home_win_prob: float = 0.5
    draw_prob: float = 0.0
    margin_sd: float = 14.0
    home_colour: str = "#1e5bd6"  # rugby colours are fine for data (light theme)
    away_colour: str = "#c8202a"
    stats: list[StatRow] = field(default_factory=list)
    source: str = "Source: rugby-pymc Bayesian rating model"

    @property
    def away_win_prob(self) -> float:
        return max(0.0, 1 - self.home_win_prob - self.draw_prob)

    @property
    def margin(self) -> float:
        return self.home_mean - self.away_mean

    @classmethod
    def from_forecast(cls, fc, **kw) -> "MatchCardData":
        """``fc`` is a ``rugby_ranking.forecast.base.Forecast``."""
        return cls(home_mean=fc.home_mean, away_mean=fc.away_mean, home_win_prob=fc.home_win_prob,
                   draw_prob=fc.draw_prob, margin_sd=fc.margin_sd or 14.0, **kw)


# ------------------------------------------------------------ plain language
def odds_phrase(p_fav: float, p_other: float) -> tuple[str, bool]:
    """Odds of the favourite beating the other side, as 'about 3 to 1'.

    Draws are ignored (ratio of the two win chances). Returns (phrase, is_even).
    """
    r = p_fav / max(p_other, 1e-6)
    if r < 1.25:
        return "about evens", True
    f = Fraction(r).limit_denominator(2)
    if f.denominator == 1:
        return f"about {f.numerator} to 1", False
    return f"about {f.numerator} to {f.denominator}", False


def headline(d: MatchCardData) -> str:
    ph, pa = d.home_win_prob, d.away_win_prob
    fav, other = (d.home, d.away) if ph >= pa else (d.away, d.home)
    phrase, even = odds_phrase(max(ph, pa), min(ph, pa))
    if even:
        return f"{d.home} v {d.away} is too close to call"
    return f"{fav} are favourites at {phrase}"


def dots_split(d: MatchCardData) -> tuple[int, int, int]:
    h, dr = round(100 * d.home_win_prob), round(100 * d.draw_prob)
    return h, dr, 100 - h - dr


# ------------------------------------------------------------ svg helpers
def _t(x, y, s, size, weight=400, fill="#000", anchor="start", family=SANS, style="normal", extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(str(s))}</text>')


def _lines(x, y, text, size, lh, width_chars, **kw):
    return "".join(_t(x, y + i * lh, ln, size, **kw) for i, ln in enumerate(textwrap.wrap(text, width_chars)))


def _frame(w, h, c, inner, source) -> str:
    grid = (f'<pattern id="g" width="24" height="24" patternUnits="userSpaceOnUse" x="12" y="12">'
            f'<path d="M24 0H0V24" fill="none" stroke="{c["grid"]}" stroke-width="1"/></pattern>')
    tab = (f'<svg x="48" y="-12" width="72" height="96" viewBox="0 0 56 56"><defs><mask id="tm" maskUnits="userSpaceOnUse" x="0" y="0" width="56" height="56">'
           '<rect width="56" height="56" fill="#fff"/>'
           + "".join(f'<circle cx="38" cy="38" r="{r}" fill="none" stroke="#000" stroke-width="3"/>' for r in (7, 15, 23, 31))
           + f'</mask></defs><rect width="56" height="56" rx="8" fill="{c["primary"]}" mask="url(#tm)"/></svg>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<defs>{grid}</defs><rect width="{w}" height="{h}" fill="{c["surface"]}"/>'
            f'<rect width="{w}" height="{h}" fill="url(#g)" opacity=".6"/>{tab}{inner}'
            + _t(48, h - 28, source, 18, 400, c["muted"], family=MONO)
            + _t(w - 48, h - 28, URL, 18, 400, c["ink"], "end", family=MONO) + "</svg>")


def _waffle(x, y, pitch, r, d: MatchCardData, c) -> str:
    h, dr, a = dots_split(d)
    cols = [d.home_colour] * h + [c["draw"]] * dr + [d.away_colour] * a
    out = ""
    for i, col in enumerate(cols):
        cx, cy = x + (i % 10) * pitch + r, y + (i // 10) * pitch + r
        out += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{col}"/>'
    return out


def _legend(x, y, d: MatchCardData, c, size=64, gap=112) -> str:
    h, dr, a = dots_split(d)
    items = [(h, d.home, d.home_colour), (a, d.away, d.away_colour)]
    if dr:
        items.append((dr, "Draw", c["draw"]))
    out = ""
    for i, (n, name, col) in enumerate(items):
        yy = y + i * gap
        out += f'<circle cx="{x+12}" cy="{yy-size*0.3}" r="12" fill="{col}"/>'
        out += _t(x + 36, yy, n, size, 900, c["ink"], style="italic")
        out += _t(x + 36 + size * 1.5, yy - size * 0.1, name, 30, 700, c["ink"])
    return out


# ------------------------------------------------------------ cards
def prediction_card(d: MatchCardData, theme="light") -> str:
    """1080x1350. Odds headline, 100-dot picture, likely score, how to read it."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    fav = d.home if d.home_win_prob >= d.away_win_prob else d.away
    inner = _lines(48, 190, headline(d), 68, 76, 28, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 360, f"{d.competition} · {d.kickoff}" + (f" · {d.venue}" if d.venue else ""), 26, 300, c["muted"])
    inner += _t(48, 470, "If this match were played 100 times…", 30, 700, c["ink"])
    inner += _waffle(48, 500, 56, 22, d, c)
    inner += _legend(680, 570, d, c)
    inner += '<rect x="48" y="1100" width="984" height="1" fill="%s"/>' % c["muted"]
    margin = abs(d.margin)
    inner += _t(48, 1160, "Most likely score", 22, 300, c["muted"])
    inner += _t(48, 1220, f"{d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 44, 900, c["ink"], style="italic")
    inner += _t(1032, 1160, "How to read this", 22, 300, c["muted"], "end")
    inner += _lines(1032, 1196, "One dot is one match out of 100. The more dots, the likelier that team wins. Upsets happen.",
                    22, 28, 34, fill=c["ink"], anchor="end", weight=300)
    return _frame(w, h, c, inner, d.source)


def prediction_card_landscape(d: MatchCardData, theme="light") -> str:
    """1200x675 (links, timelines, Bluesky)."""
    c = TOKENS[theme]
    w, h = 1200, 675
    inner = _lines(48, 150, headline(d), 56, 62, 30, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 296, f"{d.competition} · {d.kickoff}", 24, 300, c["muted"])
    inner += _legend(48, 372, d, c, size=46, gap=64)
    inner += _t(48, 604, f"Most likely score: {d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 26, 700, c["ink"])
    inner += _t(760, 108, "Out of 100 matches", 22, 700, c["ink"])
    inner += _waffle(760, 130, 40, 16, d, c)
    inner += _t(760, 562, "One dot = one match. Upsets happen.", 20, 300, c["muted"])
    return _frame(w, h, c, inner, d.source)


def stats_card(d: MatchCardData, theme="light", title: str | None = None) -> str:
    """1080x1350. Each row says in words what is measured and who is ahead."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    inner = _lines(48, 190, title or f"{d.home} v {d.away}: how they compare", 64, 72, 28, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 330, "Bold numbers mark who is ahead on each measure", 26, 300, c["muted"])
    inner += f'<circle cx="60" cy="388" r="12" fill="{d.home_colour}"/>' + _t(84, 397, d.home, 28, 700, c["ink"])
    inner += f'<circle cx="{w-48-len(d.away)*17-30}" cy="388" r="12" fill="{d.away_colour}"/>' + _t(w - 48, 397, d.away, 28, 700, c["ink"], "end")
    y0, step, bar_w = 480, 150, 360
    for i, r in enumerate(d.stats):
        y = y0 + i * step
        inner += _t(w / 2, y, r.label, 28, 400, c["ink"], "middle")
        top = max(r.home, r.away, 1e-9)
        hb, ab = (r.home > r.away) == r.higher_is_better, (r.away > r.home) == r.higher_is_better
        for side, v, col, lead in (("h", r.home, d.home_colour, hb), ("a", r.away, d.away_colour, ab)):
            ln = max(10, bar_w * abs(v) / top)
            x = w / 2 - 40 - ln if side == "h" else w / 2 + 40
            op = 1 if lead else .5
            inner += f'<rect x="{x}" y="{y+22}" width="{ln}" height="36" rx="4" fill="{col}" opacity="{op}"/>'
            tx, an = (48, "start") if side == "h" else (w - 48, "end")
            inner += _t(tx, y + 54, r.fmt.format(v), 40 if lead else 34, 900 if lead else 300, c["ink"] if lead else c["muted"], an, style="italic" if lead else "normal")
    return _frame(w, h, c, inner, d.source)
