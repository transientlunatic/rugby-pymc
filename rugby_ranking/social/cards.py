"""SVG templates for 1080x1350 (4:5) Instagram cards.

Pure functions returning SVG strings: no model needed, just numbers. Build a
``MatchCardData`` by hand or from a ``Forecast`` via ``MatchCardData.from_forecast``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from math import erf, exp, pi, sqrt

W, H = 1080, 1350
FONT = "Inter, 'DejaVu Sans', sans-serif"


@dataclass
class StatRow:
    label: str
    home: float
    away: float
    fmt: str = "{:.0f}"
    higher_is_better: bool = True


@dataclass
class MatchCardData:
    home: str
    away: str
    competition: str
    kickoff: str  # display string, e.g. "Sat 27 Dec · 15:00"
    venue: str = ""
    home_mean: float = 0.0
    away_mean: float = 0.0
    home_win_prob: float = 0.5
    draw_prob: float = 0.0
    margin_sd: float = 14.0
    home_colour: str = "#1d4ed8"
    away_colour: str = "#dc2626"
    stats: list[StatRow] = field(default_factory=list)
    footnote: str = "Bayesian rating model · 90% intervals"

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


# ---------------------------------------------------------------- helpers
def _t(x, y, s, size=32, weight=500, fill="#fff", anchor="start", opacity=1.0, spacing=0):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" opacity="{opacity}" letter-spacing="{spacing}">{escape(str(s))}</text>')


def _defs(d: MatchCardData) -> str:
    return f"""<defs>
<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1020"/><stop offset="1" stop-color="#05070f"/></linearGradient>
<radialGradient id="gh" cx="0" cy="0" r="1"><stop offset="0" stop-color="{d.home_colour}" stop-opacity=".55"/><stop offset="1" stop-color="{d.home_colour}" stop-opacity="0"/></radialGradient>
<radialGradient id="ga" cx="1" cy="0" r="1"><stop offset="0" stop-color="{d.away_colour}" stop-opacity=".55"/><stop offset="1" stop-color="{d.away_colour}" stop-opacity="0"/></radialGradient>
<linearGradient id="hb" x1="0" x2="1"><stop offset="0" stop-color="{d.home_colour}"/><stop offset="1" stop-color="{d.home_colour}" stop-opacity=".75"/></linearGradient>
<linearGradient id="ab" x1="1" x2="0"><stop offset="0" stop-color="{d.away_colour}"/><stop offset="1" stop-color="{d.away_colour}" stop-opacity=".75"/></linearGradient>
</defs>"""


def _frame(d: MatchCardData, body: str, title: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">
{_defs(d)}
<rect width="{W}" height="{H}" fill="url(#bg)"/>
<ellipse cx="0" cy="0" rx="720" ry="720" fill="url(#gh)"/>
<ellipse cx="{W}" cy="0" rx="720" ry="720" fill="url(#ga)"/>
{_t(72, 110, d.competition.upper(), 26, 700, "#9fb0d0", spacing=5)}
{_t(W-72, 110, title.upper(), 26, 700, "#fff", "end", spacing=5)}
<rect x="72" y="134" width="{W-144}" height="2" fill="#fff" opacity=".12"/>
{body}
{_t(72, H-64, d.footnote, 22, 500, "#7d8aa8")}
{_t(W-72, H-64, "@rugby-ranking", 22, 700, "#7d8aa8", "end")}
</svg>"""


def _teams_header(d: MatchCardData, y=300) -> str:
    return (_t(72, y, d.home, 74, 800, "#fff") + _t(W-72, y, d.away, 74, 800, "#fff", "end")
            + _t(W/2, y-8, "v", 34, 500, "#7d8aa8", "middle")
            + _t(72, y+52, "HOME", 22, 700, d.home_colour, spacing=4, opacity=.95)
            + _t(W-72, y+52, "AWAY", 22, 700, d.away_colour, "end", spacing=4, opacity=.95))


def _phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


# ---------------------------------------------------------------- cards
def prediction_card(d: MatchCardData) -> str:
    """Headline win probability, predicted scoreline, kick-off details."""
    ph, pd_, pa = d.home_win_prob, d.draw_prob, d.away_win_prob
    bx, bw, by, bh = 72, W - 144, 680, 84
    wh, wd = bw * ph, bw * pd_
    wa = bw - wh - wd
    bar = (f'<clipPath id="r"><rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="18"/></clipPath><g clip-path="url(#r)">'
           f'<rect x="{bx}" y="{by}" width="{wh}" height="{bh}" fill="url(#hb)"/>'
           f'<rect x="{bx+wh}" y="{by}" width="{wd}" height="{bh}" fill="#64748b"/>'
           f'<rect x="{bx+wh+wd}" y="{by}" width="{wa}" height="{bh}" fill="url(#ab)"/></g>')
    body = _teams_header(d)
    body += _t(W/2, 510, f"{d.home_mean:.0f} – {d.away_mean:.0f}", 170, 800, "#fff", "middle", spacing=-4)
    body += _t(W/2, 570, "PREDICTED SCORE", 24, 700, "#9fb0d0", "middle", spacing=6)
    body += _t(72, 650, "WIN PROBABILITY", 24, 700, "#9fb0d0", spacing=5)
    body += bar
    body += _t(bx + 24, by + 58, f"{ph*100:.0f}%", 44, 800, "#fff")
    body += _t(bx + bw - 24, by + 58, f"{pa*100:.0f}%", 44, 800, "#fff", "end")
    if pd_ >= .02:
        body += _t(bx + wh + wd/2, by + 58, f"{pd_*100:.0f}%", 26, 700, "#fff", "middle")
    fav, p = (d.home, ph) if ph >= pa else (d.away, pa)
    body += _t(72, 860, f"{fav} favoured by {abs(d.margin):.0f}", 52, 700, "#fff")
    body += _t(72, 914, f"{p*100:.0f}% to win · margin ±{d.margin_sd:.0f} (1σ)", 30, 500, "#9fb0d0")
    body += '<rect x="72" y="990" width="936" height="2" fill="#fff" opacity=".12"/>'
    body += _t(72, 1070, d.kickoff, 40, 700, "#fff")
    if d.venue:
        body += _t(72, 1122, d.venue, 30, 500, "#9fb0d0")
    return _frame(d, body, "Prediction")


def margin_card(d: MatchCardData) -> str:
    """Full predicted-margin distribution, shaded by who wins."""
    mu, sd = d.margin, d.margin_sd
    x0, x1, y0, y1 = 72, W - 72, 520, 1000
    lo, hi = -50, 50
    sx = lambda m: x0 + (m - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    pdf = lambda m: exp(-0.5 * ((m - mu) / sd) ** 2) / (sd * sqrt(2 * pi))  # noqa: E731
    ymax = pdf(mu) * 1.08
    sy = lambda v: y1 - v / ymax * (y1 - y0)  # noqa: E731
    xs = [lo + i * (hi - lo) / 200 for i in range(201)]

    def area(a, b, fill):
        pts = [(sx(max(a, m)), sy(pdf(m))) for m in xs if a <= m <= b]
        if not pts:
            return ""
        path = f"M{sx(a):.1f},{y1} " + " ".join(f"L{x:.1f},{y:.1f}" for x, y in pts) + f" L{sx(b):.1f},{y1} Z"
        return f'<path d="{path}" fill="{fill}" opacity=".85"/>'

    body = _teams_header(d)
    body += _t(72, 440, "PREDICTED MARGIN", 24, 700, "#9fb0d0", spacing=6)
    body += area(0.5, hi, "url(#hb)") + area(lo, -0.5, "url(#ab)") + area(-0.5, 0.5, "#64748b")
    for g in range(-40, 41, 10):
        body += f'<line x1="{sx(g)}" x2="{sx(g)}" y1="{y1}" y2="{y1+12}" stroke="#7d8aa8"/>'
        body += _t(sx(g), y1 + 44, abs(g), 22, 500, "#7d8aa8", "middle")
    body += f'<line x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}" stroke="#7d8aa8" stroke-width="2"/>'
    body += f'<line x1="{sx(mu)}" x2="{sx(mu)}" y1="{sy(pdf(mu))-14}" y2="{y1}" stroke="#fff" stroke-width="3" stroke-dasharray="8 8"/>'
    body += _t(sx(mu), sy(pdf(mu)) - 28, f"{'+' if mu>=0 else '−'}{abs(mu):.0f}", 40, 800, "#fff", "middle")
    body += _t(x0, y1 + 100, f"← {d.away} win by", 24, 600, d.away_colour, "start")
    body += _t(x1, y1 + 100, f"{d.home} win by →", 24, 600, d.home_colour, "end")
    # intervals
    for k, z, lab in ((1, 0.674, "50%"), (2, 1.645, "90%")):
        a, b = mu - z * sd, mu + z * sd
        body += _t(72 + (k-1)*470, 1170, f"{lab} range", 22, 700, "#9fb0d0", spacing=3)
        body += _t(72 + (k-1)*470, 1220, f"{a:+.0f} to {b:+.0f}".replace("-", "−"), 44, 800, "#fff")
    return _frame(d, body, "Margin")


def stats_card(d: MatchCardData) -> str:
    """Mirrored head-to-head bars for any list of ``StatRow``."""
    body = _teams_header(d)
    y, step = 460, 150
    bar_w = 300
    for i, r in enumerate(d.stats):
        yy = y + i * step
        tot = (r.home + r.away) or 1
        fh, fa = r.home / tot, r.away / tot
        hv, av = r.home, r.away
        h_better = (hv > av) == r.higher_is_better
        a_better = (av > hv) == r.higher_is_better
        body += _t(W/2, yy, r.label.upper(), 22, 700, "#9fb0d0", "middle", spacing=4)
        for side, f, colour, val, better in (("h", fh, "hb", hv, h_better), ("a", fa, "ab", av, a_better)):
            w = max(8, bar_w * f / max(fh, fa))
            if side == "h":
                body += f'<rect x="{W/2-50-w}" y="{yy+20}" width="{w}" height="34" rx="8" fill="url(#{colour})" opacity="{1 if better else .45}"/>'
                body += _t(72, yy + 50, r.fmt.format(val), 42, 800 if better else 500, "#fff" if better else "#9fb0d0")
            else:
                body += f'<rect x="{W/2+50}" y="{yy+20}" width="{w}" height="34" rx="8" fill="url(#{colour})" opacity="{1 if better else .45}"/>'
                body += _t(W-72, yy + 50, r.fmt.format(val), 42, 800 if better else 500, "#fff" if better else "#9fb0d0", "end")
    return _frame(d, body, "Head to head")


def prediction_card_landscape(d: MatchCardData) -> str:
    """1200x675 (16:9) variant for Bluesky / X link-card style posts."""
    w, h = 1200, 675
    ph, pd_, pa = d.home_win_prob, d.draw_prob, d.away_win_prob
    bx, bw, by, bh = 60, w - 120, 520, 64
    wh, wd = bw * ph, bw * pd_
    wa = bw - wh - wd
    bar = (f'<clipPath id="r"><rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="14"/></clipPath><g clip-path="url(#r)">'
           f'<rect x="{bx}" y="{by}" width="{wh}" height="{bh}" fill="url(#hb)"/>'
           f'<rect x="{bx+wh}" y="{by}" width="{wd}" height="{bh}" fill="#64748b"/>'
           f'<rect x="{bx+wh+wd}" y="{by}" width="{wa}" height="{bh}" fill="url(#ab)"/></g>')
    body = (_t(60, 80, d.competition.upper(), 22, 700, "#9fb0d0", spacing=4)
            + _t(w-60, 80, f"{d.kickoff}", 22, 600, "#9fb0d0", "end")
            + _t(60, 200, d.home, 64, 800) + _t(w-60, 200, d.away, 64, 800, "#fff", "end")
            + _t(w/2, 410, f"{d.home_mean:.0f} – {d.away_mean:.0f}", 150, 800, "#fff", "middle", spacing=-3)
            + _t(w/2, 460, "PREDICTED SCORE", 20, 700, "#9fb0d0", "middle", spacing=5)
            + bar + _t(bx+20, by+45, f"{ph*100:.0f}%", 36, 800) + _t(bx+bw-20, by+45, f"{pa*100:.0f}%", 36, 800, "#fff", "end")
            + _t(60, h-24, d.footnote, 18, 500, "#7d8aa8") + _t(w-60, h-24, "@rugby-ranking", 18, 700, "#7d8aa8", "end"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}">'
            f'{_defs(d)}<rect width="{w}" height="{h}" fill="url(#bg)"/>'
            f'<ellipse cx="0" cy="0" rx="560" ry="560" fill="url(#gh)"/><ellipse cx="{w}" cy="0" rx="560" ry="560" fill="url(#ga)"/>{body}</svg>')
