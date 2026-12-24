"""Long-form cards: game-day preview (everything on one image) and Sunday evaluation.

Both reuse the Kentigern frame and helpers from ``cards.py``. The game-day card
is 1080 wide and tall (about 1:2.4): fine for Bluesky, stories and the web;
Instagram feed posts are capped at 4:5, so split it at the section breaks
(``GAMEDAY_SECTIONS``) for a carousel.
"""

from __future__ import annotations

from rugby_ranking.social.cards import (
    TOKENS, MatchCardData, _frame, _form_rows, _lines, _range, _range_text, _strength_plot, _t, _winbar, headline,
)

# y offsets of each section in the game-day card, for carousel splitting
GAMEDAY_SECTIONS = {"headline": 0, "odds": 440, "margin": 660, "strength": 1050, "form": 1520, "lineups": 1790}


def _section_title(y, text, c, w=1080):
    return _t(48, y, text, 24, 300, c["muted"]) + f'<rect x="48" y="{y+14}" width="{w-96}" height="1" fill="{c["muted"]}" opacity=".35"/>'


def _lineups(y, d: MatchCardData, c, w=1080) -> str:
    """Two columns of starters with the model's player-impact estimate as a bar."""
    out = _section_title(y, "Starting XV · player impact (points added per game)", c)
    colw, gap = 480, 24
    for k, (team, col, xi, pl) in enumerate(((d.home, d.home_colour, 48, d.home_lineup), (d.away, d.away_colour, 48 + colw + gap + 0, d.away_lineup))):
        x = 48 + k * (colw + gap)
        out += _t(x, y + 62, team, 30, 700, c["ink"])
        mx = max([abs(p.impact) for p in d.home_lineup + d.away_lineup] + [1e-9])
        zero = x + colw - 140
        for i, p in enumerate(pl[:15]):
            yy = y + 104 + i * 46
            out += _t(x, yy, p.number, 20, 700, c["muted"])
            out += _t(x + 34, yy, p.name, 24, 400, c["ink"])
            ln = abs(p.impact) / mx * 90
            bx = zero if p.impact >= 0 else zero - ln
            out += f'<rect x="{bx:.1f}" y="{yy-18}" width="{max(ln, 2):.1f}" height="20" rx="2" fill="{col}" opacity="{1 if p.impact >= 0 else .45}"/>'
            out += _t(x + colw, yy, f"{p.impact:+.1f}".replace("-", "−"), 22, 700, c["ink"], "end")
    out += _t(48, y + 104 + 15 * 46 + 10, "Impact: model estimate vs an average player in that position. Bench not shown.", 20, 300, c["muted"])
    return out


def _compact_form(y, d, c, theme):
    return _form_rows(48, y, d, c, theme)


def gameday_card(d: MatchCardData, theme="light") -> str:
    """Everything for game day on one tall image."""
    c = TOKENS[theme]
    w, h = 1080, 2760
    parts = [_lines(48, 190, headline(d), 68, 76, 28, fill=c["ink"], family=SERIF_, style="italic")]
    parts.append(_t(48, 350, f"{d.competition} · {d.kickoff}" + (f" · {d.venue}" if d.venue else ""), 26, 300, c["muted"]))
    parts.append(_t(48, 400, f"Most likely score: {d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 30, 700, c["ink"]))
    parts.append(_section_title(GAMEDAY_SECTIONS["odds"] + 50, "Chance of winning", c))
    parts.append(_winbar(48, GAMEDAY_SECTIONS["odds"] + 140, 984, 56, d, c, 40))
    m = GAMEDAY_SECTIONS["margin"]
    fav = d.home if d.margin >= 0 else d.away
    parts.append(_section_title(m + 50, "Likely margin", c))
    parts.append(_t(48, m + 120, f"{fav} by {abs(d.margin):.0f} points", 48, 900, c["ink"], style="italic"))
    parts.append(_range(48 + 40, m + 210, 984 - 80, d, c))
    parts.append(_t(48, m + 340, _range_text(d), 26, 400, c["ink"]))
    s = GAMEDAY_SECTIONS["strength"]
    parts.append(_section_title(s + 50, "Team strength over the last 12 months", c))
    parts.append(_strength_plot(d, c, 120, 840, s + 110, s + 390, 20))
    parts.append(_compact_form(GAMEDAY_SECTIONS["form"] + 50, d, c, theme))
    parts.append(_lineups(GAMEDAY_SECTIONS["lineups"] + 50, d, c))
    return _frame(w, h, c, "".join(parts), d.source, f"Game day · {d.home} v {d.away}")


from rugby_ranking.social.cards import SERIF as SERIF_  # noqa: E402


# ------------------------------------------------------------------ evaluation
def _verdict(d: MatchCardData) -> tuple[str, str]:
    hs, as_ = d.result
    winner_home = hs > as_
    if hs == as_:
        return "A draw, which the model gave about 1 in %d" % max(1, round(1 / max(d.draw_prob, .01))), "draw"
    win, lose = (d.home, d.away) if winner_home else (d.away, d.home)
    p = d.home_win_prob if winner_home else d.away_win_prob
    if p >= .6:
        return f"{win} won, as the model expected", "expected"
    if p >= .4:
        return f"{win} won a close one", "close"
    return f"An upset: {win} won at about {max(2, round(1 / p))} to 1 against", "upset"


def evaluation_card(d: MatchCardData, theme="light") -> str:
    """Sunday-evening review: what the model said against what happened."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    hs, as_ = d.result
    text, kind = _verdict(d)
    inner = _lines(48, 190, text, 68, 76, 28, fill=c["ink"], family=SERIF_, style="italic")
    inner += _t(48, 370, f"{d.home} {hs} – {as_} {d.away}", 56, 900, c["ink"], style="italic")
    inner += _t(48, 416, f"Model predicted {d.home_mean:.0f} – {d.away_mean:.0f}", 26, 300, c["muted"])
    # what the model said
    inner += _t(48, 480, "What the model said", 24, 300, c["muted"])
    inner += _winbar(48, 560, 984, 48, d, c, 36)
    # margin with actual result marked
    margin_actual = hs - as_
    inner += _t(48, 720, "Where the result landed (● predicted, ▼ actual)", 24, 300, c["muted"])
    inner += _range(88, 800, 904, d, c)
    lo, hi = -40, 40
    ax = 88 + (max(lo, min(hi, margin_actual)) - lo) / (hi - lo) * 904
    inner += f'<path d="M{ax-14} 774 L{ax+14} 774 L{ax} 796 Z" fill="{c["ink"]}"/>'
    inner += _t(ax, 756, f"Actual: {d.home if margin_actual>=0 else d.away} by {abs(margin_actual)}", 24, 700, c["ink"], "middle")
    z = abs(margin_actual - d.margin) / d.margin_sd
    where = "inside the middle half of likely results" if z <= .674 else "inside the nine-in-ten range" if z <= 1.645 else "outside the nine-in-ten range"
    inner += _t(48, 960, f"The margin landed {where}.", 26, 400, c["ink"])
    if d.season_record:
        k, n = d.season_record
        inner += _t(48, 1040, "Model this season", 24, 300, c["muted"])
        inner += _t(48, 1100, f"{k} of {n} winners called ({100*k/n:.0f}%)", 44, 900, c["ink"], style="italic")
    if d.standouts:
        inner += _t(48, 1150, "Standouts", 24, 300, c["muted"])
        for i, st in enumerate(d.standouts[:3]):
            inner += _t(48, 1190 + i * 34, f"{st.name} ({st.team}): {st.text}", 24, 400, c["ink"])
    return _frame(w, h, c, inner, d.source, f"Match review · {d.home} v {d.away}")
