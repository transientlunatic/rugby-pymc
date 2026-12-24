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
# One subtle accent per competition (top band, title, pill) so a long thread of posts stays legible.
ACCENTS = {  # Kentigern categorical hues cat-1..cat-6 (light, dark); gold darkened for text on parchment, see docs
    "URC": ("#6250d6", "#9085e9"),          # cat-4 indigo
    "PREMIERSHIP": ("#e34948", "#e66767"),  # cat-6 red
    "TOP 14": ("#2a78d6", "#3987e5"),       # cat-2 blue
    "CHAMPIONS": ("#b86e00", "#c98500"),    # cat-1 gold (viz-warn on light: cat-1 itself is 1.9:1)
    "CHALLENGE": ("#008300", "#0ca30c"),    # cat-5 green (viz-good on dark for contrast)
    "SUPER": ("#d4521e", "#d95926"),        # cat-3 orange, darkened on light for 3:1 title text
}


def accent_for(label: str, c: dict) -> str:
    """Accent colour for a competition label such as "URC · Round 8"; the theme primary if unknown."""
    up = (label or "").upper()
    for key, (light, dark) in ACCENTS.items():
        if key in up:
            return dark if c["surface"] == TOKENS["dark"]["surface"] else light
    return c["primary"]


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
class FormResult:
    """One recent match for a team: opponent code and the team's score first."""
    opponent: str  # e.g. "ULS"
    scored: int
    conceded: int
    home: bool = True
    label: str = ""  # optional caption override, e.g. "Mar 25"

    @property
    def result(self) -> str:
        return "W" if self.scored > self.conceded else "L" if self.scored < self.conceded else "D"


@dataclass
class Player:
    number: int
    position: str
    name: str
    kicker: bool = False  # took most of the team's kicks in recent matches
    impact: float | None = None  # optional model estimate: points per game added vs an average player
    apps: int | None = None  # appearances this season
    points: int | None = None  # points scored this season


@dataclass
class Standout:
    name: str
    team: str
    text: str  # plain-words line, e.g. "2 tries and 14 carries"


@dataclass
class StrengthSeries:
    """A team's rating through time, in points better than an average team."""
    labels: list[str]  # x tick labels, e.g. months
    mean: list[float]
    sd: list[float]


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
    home_form: list[FormResult] = field(default_factory=list)  # oldest first
    away_form: list[FormResult] = field(default_factory=list)
    home_strength: StrengthSeries | None = None
    away_strength: StrengthSeries | None = None
    home_lineup: list[Player] = field(default_factory=list)
    away_lineup: list[Player] = field(default_factory=list)
    result: tuple[int, int] | None = None  # actual (home, away) once played
    season_record: tuple[int, int] | None = None  # (winners called, matches) so far
    lineup_title: str = "Starting XV"
    standouts: list[Standout] = field(default_factory=list)
    meetings: list[FormResult] = field(default_factory=list)  # home side's results v away side, oldest first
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
        return f"{d.home} v {d.away}"
    return f"{fav} are favourites at {phrase}"


def margin_phrase(d: MatchCardData) -> str:
    """"Leinster by 5 points", or a plain "Level" when the middle of the forecast is under a point."""
    fav = d.home if d.margin >= 0 else d.away
    n = round(abs(d.margin))
    if n == 0:
        return "Level at the final whistle"
    return f"{fav} by {n} point{'s' if n != 1 else ''}"


def is_even(d: MatchCardData) -> bool:
    return odds_phrase(max(d.home_win_prob, d.away_win_prob), min(d.home_win_prob, d.away_win_prob))[1]


def _headline_svg(x, y, d: MatchCardData, c, size=68, lh=76, width=28, family=None, accent=None) -> str:
    """The serif headline; a close match gets its two teams and a "Too close to call" pill."""
    fam = family or SERIF
    lines = textwrap.wrap(headline(d), width)
    out = "".join(_t(x, y + i * lh, ln, size, fill=c["ink"], family=fam, style="italic") for i, ln in enumerate(lines))
    if is_even(d):
        col = accent or c["primary"]
        py = y + (len(lines) - 1) * lh + 28
        out += (f'<rect x="{x}" y="{py}" width="272" height="44" rx="22" fill="{col}" fill-opacity=".14" stroke="{col}" stroke-width="2"/>'
                + _t(x + 136, py + 30, "Too close to call", 24, 700, col, "middle"))
    return out


# ------------------------------------------------------------ svg helpers
def _t(x, y, s, size, weight=400, fill="#000", anchor="start", family=SANS, style="normal", extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(str(s))}</text>')


def _lines(x, y, text, size, lh, width_chars, **kw):
    return "".join(_t(x, y + i * lh, ln, size, **kw) for i, ln in enumerate(textwrap.wrap(text, width_chars)))


def _frame(w, h, c, inner, source, title="", accent=None) -> str:
    accent = accent or c["primary"]
    inner = (_t(48, 84, title, 30, 700, accent, family=SANS, extra='letter-spacing="1"') if title else "") + inner
    inner = f'<rect width="{w}" height="10" fill="{accent}"/>' + inner
    grid = (f'<pattern id="g" width="24" height="24" patternUnits="userSpaceOnUse" x="12" y="12">'
            f'<path d="M24 0H0V24" fill="none" stroke="{c["grid"]}" stroke-width="1"/></pattern>')
    tab = (f'<svg x="48" y="-12" width="72" height="96" viewBox="0 0 56 56"><defs><mask id="tm" maskUnits="userSpaceOnUse" x="0" y="0" width="56" height="56">'
           '<rect width="56" height="56" fill="#fff"/>'
           + "".join(f'<circle cx="38" cy="38" r="{r}" fill="none" stroke="#000" stroke-width="3"/>' for r in (7, 15, 23, 31))
           + f'</mask></defs><rect width="56" height="56" rx="8" fill="{c["primary"]}" mask="url(#tm)"/></svg>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<defs>{grid}</defs><rect width="{w}" height="{h}" fill="{c["surface"]}"/>'
            f'<rect width="{w}" height="{h}" fill="url(#g)" opacity=".25"/>{inner}'
            + _t(48, h - 28, source, 18, 400, c["muted"], family=MONO)
            + _t(w - 48, h - 28, URL, 18, 400, c["ink"], "end", family=MONO) + "</svg>")


def _winbar(x, y, w, hgt, d: MatchCardData, c, size=34) -> str:
    """One bar split by win chance, each share labelled directly."""
    ph, pd_, pa = d.home_win_prob, d.draw_prob, d.away_win_prob
    xs = [(ph, d.home_colour, f"{d.home} {ph*100:.0f}%"), (pd_, c["draw"], ""), (pa, d.away_colour, f"{d.away} {pa*100:.0f}%")]
    out, cx = "", x
    for frac, col, _ in xs:
        out += f'<rect x="{cx:.1f}" y="{y}" width="{w*frac:.1f}" height="{hgt}" fill="{col}"/>'
        cx += w * frac
    out += f'<rect x="{x}" y="{y}" width="{w}" height="{hgt}" fill="none" stroke="{c["surface"]}" stroke-width="0"/>'
    out += _t(x, y - 18, f"{d.home}  {ph*100:.0f}%", size, 900, c["ink"], style="italic")
    out += _t(x + w, y - 18, f"{pa*100:.0f}%  {d.away}", size, 900, c["ink"], "end", style="italic")
    out += _t(x, y + hgt + 28, "home", 20, 300, c["muted"]) + _t(x + w, y + hgt + 28, "away", 20, 300, c["muted"], "end")
    if pd_ >= .02:
        out += _t(x + w * ph + w * pd_ / 2, y + hgt + 28, f"draw {pd_*100:.0f}%", 20, 300, c["muted"], "middle")
    return out


def _range(x, y, w, d: MatchCardData, c, size=24) -> str:
    """Likely margin as a credible band: 50% and 90% ranges on a plain axis."""
    lo, hi = -40, 40
    sx = lambda m: x + (m - lo) / (hi - lo) * w  # noqa: E731
    mu, sd = d.margin, d.margin_sd
    clamp = lambda m: max(lo, min(hi, m))  # noqa: E731
    out = f'<line x1="{x}" x2="{x+w}" y1="{y}" y2="{y}" stroke="{c["muted"]}" stroke-width="2"/>'
    out += f'<rect x="{sx(clamp(mu-1.645*sd)):.1f}" y="{y-14}" width="{sx(clamp(mu+1.645*sd))-sx(clamp(mu-1.645*sd)):.1f}" height="28" rx="4" fill="{c["primary"]}" opacity=".3"/>'
    out += f'<rect x="{sx(clamp(mu-.674*sd)):.1f}" y="{y-14}" width="{sx(clamp(mu+.674*sd))-sx(clamp(mu-.674*sd)):.1f}" height="28" rx="4" fill="{c["primary"]}" opacity=".7"/>'
    out += f'<circle cx="{sx(clamp(mu)):.1f}" cy="{y}" r="11" fill="{c["ink"]}"/>'
    out += f'<line x1="{sx(0)}" x2="{sx(0)}" y1="{y-26}" y2="{y+26}" stroke="{c["ink"]}" stroke-width="2"/>'
    for m in range(-40, 41, 10):
        out += f'<line x1="{sx(m)}" x2="{sx(m)}" y1="{y+20}" y2="{y+30}" stroke="{c["muted"]}" stroke-width="2"/>'
        out += _t(sx(m), y + 54, abs(m) if m else 0, size - 2, 400, c["muted"], "middle")
    out += f'<line x1="{x}" x2="{x+w}" y1="{y+20}" y2="{y+20}" stroke="{c["muted"]}" stroke-width="1"/>'
    out += _t(x + w / 2, y + 90 + (size - 24), "Winning margin (points)", size - 2, 300, c["muted"], "middle")
    out += _t(x, y + 90 + (size - 24), f"← {d.away} ahead", size - 2, 400, c["muted"]) + _t(x + w, y + 90 + (size - 24), f"{d.home} ahead →", size - 2, 400, c["muted"], "end")
    return out


def _range_text(d: MatchCardData) -> str:
    lo, hi = d.margin - 1.645 * d.margin_sd, d.margin + 1.645 * d.margin_sd
    f = lambda m: f"{d.home} by {m:.0f}" if m >= 0.5 else (f"{d.away} by {-m:.0f}" if m <= -0.5 else "a draw")  # noqa: E731
    return f"Likely range: {f(lo)} to {f(hi)}"


FORM_FILL = {"light": {"W": "#008300", "L": "#e34948", "D": "#898781"},
             "dark": {"W": "#008300", "L": "#e66767", "D": "#898781"}}
FORM_TEXT = {"light": {"W": "#ffffff", "L": "#2c1e10", "D": "#ffffff"},
             "dark": {"W": "#ffffff", "L": "#0e1521", "D": "#ffffff"}}


def _tiles(x, yy, form, theme, gap=8, tw=150, th=60):
    out = ""
    for i, m in enumerate(form[-5:]):
        tx = x + i * (tw + gap)
        res, tc = m.result, FORM_TEXT[theme][m.result]
        out += f'<rect x="{tx}" y="{yy}" width="{tw}" height="{th}" rx="4" fill="{FORM_FILL[theme][res]}"/>'
        out += _t(tx + tw / 2, yy + 28, f"{res} {m.scored}–{m.conceded}", 27, 900, tc, "middle")
        out += _t(tx + tw / 2, yy + 50, (f"{m.label} · {'H' if m.home else 'A'}" if m.label else f"{'H' if m.home else 'A'} · {m.opponent}"), 19, 400, tc, "middle")
    return out


def _form_rows(x, y, d: MatchCardData, c, theme, w=984) -> str:
    """Recent results for each side, then their meetings. Letter + score so colour isn't the only cue."""
    out = _t(x, y, "Recent form · green win, red loss, grey draw", 24, 300, c["muted"]) + _t(x + w, y, "H = home, A = away · oldest → latest", 20, 300, c["muted"], "end")
    rows = [(d.home, "", d.home_form, d.home_colour), (d.away, "", d.away_form, d.away_colour)]
    if d.meetings:
        poss = "'" if d.home.endswith("s") else "'s"
        rows.append(("Head to head", f"{d.home}{poss} results", d.meetings, d.home_colour))
    pitch, lab = 68, 200
    for r, (name, sub, form, col) in enumerate(rows):
        yy = y + 20 + r * pitch
        out += f'<circle cx="{x+10}" cy="{yy+(24 if sub else 30)}" r="9" fill="{col}"/>'
        out += _t(x + 28, yy + (30 if sub else 38), name, 26, 700, c["ink"])
        if sub:
            out += _t(x + 28, yy + 54, sub, 18, 300, c["muted"])
        out += _tiles(x + lab, yy, form, theme)
    return out


# ------------------------------------------------------------ cards
def prediction_card(d: MatchCardData, theme="light") -> str:
    """1080x1350. Odds headline, 100-dot picture, likely score, how to read it."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    fav = d.home if d.home_win_prob >= d.away_win_prob else d.away
    acc = accent_for(d.competition, c)
    inner = _headline_svg(48, 190, d, c, 68, 76, 28, accent=acc)
    inner += _t(48, 360, f"{d.competition} · {d.kickoff}" + (f" · {d.venue}" if d.venue else ""), 26, 300, c["muted"])
    inner += _t(48, 410, f"Most likely score: {d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 30, 700, c["ink"])
    inner += _t(48, 470, "Chance of winning", 24, 300, c["muted"])
    inner += _winbar(48, 540, 984, 56, d, c, 40)
    inner += _t(48, 700, "Likely margin", 26, 300, c["muted"])
    inner += _t(48, 760, margin_phrase(d), 52, 900, c["ink"], style="italic")
    inner += _range(48 + 40, 860, 984 - 80, d, c)
    inner += _t(48, 990, _range_text(d), 26, 400, c["ink"])
    if d.home_form or d.away_form or d.meetings:
        inner += _form_rows(48, 1030, d, c, theme)
    return _frame(w, h, c, inner, d.source, f"Match prediction · {d.home} v {d.away}", acc)


def prediction_card_landscape(d: MatchCardData, theme="light") -> str:
    """1200x675 (links, timelines, Bluesky)."""
    c = TOKENS[theme]
    w, h = 1200, 675
    acc = accent_for(d.competition, c)
    inner = _headline_svg(48, 160, d, c, 56, 62, 30, accent=acc)
    inner += _t(48, 270, f"{d.competition} · {d.kickoff}", 24, 300, c["muted"])
    inner += _t(48, 308, f"Most likely score: {d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 26, 700, c["ink"])
    inner += _winbar(48, 372, 1104, 40, d, c, 32)
    inner += _range(48 + 40, 500, 1104 - 80, d, c, 20)
    inner += _t(48, 458, _range_text(d), 22, 400, c["ink"])
    return _frame(w, h, c, inner, d.source, f"Match prediction · {d.home} v {d.away}", acc)


def stats_card(d: MatchCardData, theme="light", title: str | None = None) -> str:
    """1080x1350. Each row says in words what is measured and who is ahead."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    inner = _lines(48, 190, title or f"{d.home} v {d.away}: how they compare", 64, 72, 28, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 330, "Bold = ahead", 26, 300, c["muted"])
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
    return _frame(w, h, c, inner, d.source, f"Team comparison · {d.home} v {d.away}", accent_for(d.competition, c))


def _strength_plot(d: MatchCardData, c, x0, x1, y0, y1, fs=22) -> str:
    inner = ""
    hs, as_ = d.home_strength, d.away_strength
    n = len(hs.mean)
    lo = min(min(m - 0.674 * s_ for m, s_ in zip(t.mean, t.sd)) for t in (hs, as_))
    hi = max(max(m + 0.674 * s_ for m, s_ in zip(t.mean, t.sd)) for t in (hs, as_))
    step = 5
    lo, hi = (lo // step) * step, -(-hi // step) * step
    sx = lambda i: x0 + i / (n - 1) * (x1 - x0)  # noqa: E731
    sy = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
    v = lo
    while v <= hi:
        inner += f'<line x1="{x0}" x2="{x1}" y1="{sy(v)}" y2="{sy(v)}" stroke="{c["muted"]}" stroke-width="{2 if v == 0 else 1}" opacity="{.9 if v == 0 else .25}"/>'
        inner += _t(x0 - 14, sy(v) + 8, (f"{v:+.0f}".replace("-", "−") if v else "0"), fs, 400, c["muted"], "end")
        v += step
    for i, lab in enumerate(hs.labels):
        if i % 3 == 0 or i == n - 1:
            if i == n - 2 or (i % 3 == 0 and i == n - 2):
                continue
            inner += _t(sx(i), y1 + 40, lab, fs, 400, c["muted"], "middle")
    inner += _t(x0, y1 + 84, "Rating: points better than an average team (shaded: middle half of likely values)", 20, 300, c["muted"])
    for t, col, name in ((hs, d.home_colour, d.home), (as_, d.away_colour, d.away)):
        up = " ".join(f"{sx(i):.1f},{sy(m + 0.674 * s_):.1f}" for i, (m, s_) in enumerate(zip(t.mean, t.sd)))
        dn = " ".join(f"{sx(i):.1f},{sy(m - 0.674 * s_):.1f}" for i, (m, s_) in reversed(list(enumerate(zip(t.mean, t.sd)))))
        inner += f'<polygon points="{up} {dn}" fill="{col}" opacity=".18"/>'
        inner += f'<polyline points="{" ".join(f"{sx(i):.1f},{sy(m):.1f}" for i, m in enumerate(t.mean))}" fill="none" stroke="{col}" stroke-width="5" stroke-linejoin="round"/>'
        inner += f'<circle cx="{sx(n-1)}" cy="{sy(t.mean[-1])}" r="9" fill="{col}"/>'
    # direct labels at the right end, nudged apart
    ys = sorted([(sy(hs.mean[-1]), d.home, d.home_colour, hs.mean[-1]), (sy(as_.mean[-1]), d.away, d.away_colour, as_.mean[-1])])
    if ys[1][0] - ys[0][0] < 60:
        ys[0] = (ys[0][0] - 30, *ys[0][1:]); ys[1] = (ys[1][0] + 30, *ys[1][1:])
    for yy, name, col, val in ys:
        inner += _t(x1 + 18, yy - 4, name, 26, 700, c["ink"]) + _t(x1 + 18, yy + 24, f"{val:+.1f}".replace("-", "−"), 24, 400, c["muted"])
    return inner


def strength_card(d: MatchCardData, theme="light") -> str:
    """1080x1350 slide 2: both teams' strength over time, 90% bands, direct end labels."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    hs, as_ = d.home_strength, d.away_strength
    gap = hs.mean[-1] - as_.mean[-1]
    lead = d.home if gap >= 0 else d.away
    inner = _lines(48, 190, f"{lead} are rated {abs(gap):.0f} points stronger", 68, 76, 28, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 330, "Rating through the last 12 months", 26, 300, c["muted"])
    inner += _strength_plot(d, c, 120, 860, 440, 1080)
    return _frame(w, h, c, inner, d.source, f"Team strength · {d.home} v {d.away}", accent_for(d.competition, c))
