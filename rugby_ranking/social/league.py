"""League-wide weekly cards: round preview, round review, and the table."""

from __future__ import annotations

from dataclasses import dataclass

from rugby_ranking.social.cards import TOKENS, SERIF, _frame, _lines, _t, accent_for


@dataclass
class RoundRow:
    home: str
    away: str
    when: str  # kick-off text
    p_home: float
    p_draw: float
    home_colour: str = "#1e5bd6"
    away_colour: str = "#c8202a"
    score: tuple[int, int] | None = None

    @property
    def p_away(self):
        return max(0.0, 1 - self.p_home - self.p_draw)

    @property
    def called(self) -> bool | None:
        if not self.score or self.score[0] == self.score[1]:
            return None
        return (self.p_home > self.p_away) == (self.score[0] > self.score[1])

    @property
    def winner_prob(self):
        if not self.score or self.score[0] == self.score[1]:
            return None
        return self.p_home if self.score[0] > self.score[1] else self.p_away


@dataclass
class TableRow:
    team: str
    played: int
    won: int
    drawn: int
    lost: int
    diff: int
    points: int
    moved: int = 0  # places gained since the previous round
    strength: list[float] | None = None  # rating through time, oldest first


def _bar(x, y, w, hgt, r: RoundRow, c):
    out, cx = "", x
    for frac, col in ((r.p_home, r.home_colour), (r.p_draw, c["draw"]), (r.p_away, r.away_colour)):
        out += f'<rect x="{cx:.1f}" y="{y}" width="{w*frac:.1f}" height="{hgt}" fill="{col}"/>'
        cx += w * frac
    return out


def round_preview_card(rows: list[RoundRow], round_label: str, competition: str, theme="light") -> str:
    c = TOKENS[theme]
    w, h = 1080, 1350
    fav = sum(1 for r in rows if max(r.p_home, r.p_away) >= .6)
    close = sum(1 for r in rows if max(r.p_home, r.p_away) < .5 + .1 and r.p_home < .6 and r.p_away < .6)
    head = f"{round_label}: {fav} clear favourites and {close} close calls"
    inner = _lines(48, 180, head, 64, 70, 30, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 330, "Chance of winning in each match", 24, 300, c["muted"])
    top, pitch = 380, 112
    for i, r in enumerate(rows):
        y = top + i * pitch
        inner += _t(48, y, r.home, 30, 700 if r.p_home >= r.p_away else 400, c["ink"])
        inner += _t(1032, y, r.away, 30, 700 if r.p_away > r.p_home else 400, c["ink"], "end")
        inner += _bar(48, y + 14, 984, 26, r, c)
        inner += _t(48, y + 68, f"{r.p_home*100:.0f}%", 24, 900, c["ink"], style="italic")
        inner += _t(1032, y + 68, f"{r.p_away*100:.0f}%", 24, 900, c["ink"], "end", style="italic")
        inner += _t(540, y + 68, r.when, 20, 300, c["muted"], "middle")
    return _frame(w, h, c, inner, "Source: rugby-pymc Bayesian rating model", f"{competition} · {round_label} preview", accent_for(competition, c))


def round_review_card(rows: list[RoundRow], round_label: str, competition: str, theme="light") -> str:
    c = TOKENS[theme]
    w, h = 1080, 1350
    decided = [r for r in rows if r.called is not None]
    k = sum(1 for r in decided if r.called)
    upsets = [r for r in decided if not r.called]
    head = f"The model called {k} of {len(decided)} winners in {round_label}"
    inner = _lines(48, 180, head, 64, 70, 30, fill=c["ink"], family=SERIF, style="italic")
    inner += _t(48, 330, "Result, and what the model gave the winner", 24, 300, c["muted"])
    top, pitch = 392, 112
    for i, r in enumerate(rows):
        y = top + i * pitch
        hw, aw = r.score[0] > r.score[1], r.score[1] > r.score[0]
        inner += _t(48, y, r.home, 30, 700 if hw else 400, c["ink"])
        inner += _t(1032, y, r.away, 30, 700 if aw else 400, c["ink"], "end")
        inner += _t(540, y + 4, f"{r.score[0]} – {r.score[1]}", 44, 900, c["ink"], "middle", style="italic")
        p = r.winner_prob
        if p is None:
            tag, col = "Draw", c["muted"]
        elif r.called:
            tag, col = f"Called · gave the winner {p*100:.0f}%", c["muted"]
        elif p >= .4:
            tag, col = f"Narrow upset · gave the winner {p*100:.0f}%", c["primary"]
        else:
            tag, col = f"Upset · gave the winner {p*100:.0f}% (about 1 in {max(2, round(1/p))})", c["primary"]
        inner += _t(540, y + 40, tag, 20, 700 if r.called is False else 300, col, "middle")
        inner += f'<rect x="48" y="{y+54}" width="984" height="1" fill="{c["muted"]}" opacity=".25"/>'
    return _frame(w, h, c, inner, "Source: rugby-pymc Bayesian rating model", f"{competition} · {round_label} review", accent_for(competition, c))


def table_card(rows: list[TableRow], round_label: str, competition: str, theme="light", note: str = "") -> str:
    c = TOKENS[theme]
    w, h = 1080, 1350
    lead = rows[0]
    inner = _lines(48, 180, f"{lead.team} lead the table after {round_label}", 64, 70, 30, fill=c["ink"], family=SERIF, style="italic")
    allv = [v for r in rows if r.strength for v in r.strength]
    cols = [("P", 600), ("W", 668), ("D", 736), ("L", 804), ("+/−", 892), ("Pts", 980), ("", 1032)]
    y0 = 330
    inner += _t(48, y0, "League table", 24, 300, c["muted"])
    if allv:
        inner += _t(350, y0, "Strength, 12 months", 20, 300, c["muted"])
    for lab, x in cols[:-1]:
        inner += _t(x, y0, lab, 22, 300, c["muted"], "end")
    pitch = 54
    for i, r in enumerate(rows):
        y = y0 + 54 + i * pitch
        if i % 2 == 0:
            inner += f'<rect x="40" y="{y-36}" width="1000" height="{pitch}" fill="{c["muted"]}" opacity=".08"/>'
        inner += _t(48, y, i + 1, 24, 400, c["muted"])
        inner += _t(96, y, r.team, 28, 700 if i < 8 else 400, c["ink"])
        if r.strength:
            sx0, sw, sh = 350, 170, 34
            lo_, hi_ = min(r.strength), max(r.strength)
            mid, span = (lo_ + hi_) / 2, max(hi_ - lo_, 6.0)  # each line on its own scale, at least 6 points tall
            pts = [(sx0 + k / (len(r.strength) - 1) * sw, y - 9 + sh / 2 - ((v - mid) / span + .5) * sh) for k, v in enumerate(r.strength)]
            inner += f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{c["primary"]}" stroke-width="2.5" stroke-linejoin="round"/>'
            inner += f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="4.5" fill="{c["primary"]}"/>'
        for (lab, x), v in zip(cols, (r.played, r.won, r.drawn, r.lost, f"{r.diff:+d}".replace("-", "−"), r.points)):
            inner += _t(x, y, v, 26 if lab != "Pts" else 28, 900 if lab == "Pts" else 400, c["ink"], "end", style="italic" if lab == "Pts" else "normal")
        if r.moved:
            inner += _t(1032, y, f"{'▲' if r.moved > 0 else '▼'}{abs(r.moved)}", 22, 700, c["primary"] if r.moved > 0 else c["muted"], "end")
    inner += _t(48, y0 + 54 + len(rows) * pitch + 20, "Bold: top eight. ▲▼ places moved this round. Lines: strength trend." + note, 20, 300, c["muted"])
    return _frame(w, h, c, inner, "Source: Rugby-Data match results", f"{competition} · Table after {round_label}", accent_for(competition, c))
