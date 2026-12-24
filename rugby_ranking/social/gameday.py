"""Long-form cards: game-day preview (everything on one image) and Sunday evaluation.

Both reuse the Kentigern frame and helpers from ``cards.py``. The game-day card
is 1080 wide and tall (about 1:2.4): fine for Bluesky, stories and the web;
Instagram feed posts are capped at 4:5, so split it at the section breaks
(``GAMEDAY_SECTIONS``) for a carousel.
"""

from __future__ import annotations

from rugby_ranking.social.cards import (
    TOKENS, MatchCardData, _frame, _headline_svg, accent_for, _form_rows, _lines, _range, _range_text, _strength_plot, _t, _winbar, headline,
)

# y offsets of each section in the game-day card, for carousel splitting
GAMEDAY_SECTIONS = {"headline": 0, "odds": 440, "margin": 660, "strength": 1050, "form": 1520, "lineups": 1790}


def _section_title(y, text, c, w=1080):
    return _t(48, y, text, 24, 300, c["muted"]) + f'<rect x="48" y="{y+14}" width="{w-96}" height="1" fill="{c["muted"]}" opacity=".35"/>'


def _lineups(y, d: MatchCardData, c, w=1080) -> str:
    """Two columns of starters with season appearances and points."""
    out = _section_title(y, d.lineup_title, c)
    colw, gap = 480, 24
    for k, (team, pl) in enumerate(((d.home, d.home_lineup), (d.away, d.away_lineup))):
        x = 48 + k * (colw + gap)
        out += _t(x, y + 62, team, 30, 700, c["ink"])
        has_imp = any(p.impact is not None for p in pl)
        r = 90 if has_imp else 0
        out += _t(x + colw - 80 - r, y + 62, "Apps", 18, 300, c["muted"], "end") + _t(x + colw - r, y + 62, "Points", 18, 300, c["muted"], "end")
        if has_imp:
            out += _t(x + colw, y + 62, "Impact", 18, 300, c["muted"], "end")
        for i, p in enumerate(pl[:15]):
            yy = y + 104 + i * 46
            out += _t(x, yy, p.number, 20, 700, c["muted"])
            out += _t(x + 34, yy, p.name, 24, 400, c["ink"])
            if p.kicker:
                out += _t(x + 34 + 13 * len(p.name) + 14, yy, "kicker", 18, 300, c["muted"], style="italic")
            out += _t(x + colw - 80 - r, yy, "–" if p.apps is None else p.apps, 22, 400, c["muted"], "end")
            out += _t(x + colw - r, yy, "–" if p.points is None else p.points, 22, 700 if p.points else 400,
                      c["ink"] if p.points else c["muted"], "end")
            if has_imp:
                if p.impact is None:
                    out += _t(x + colw, yy, "–", 22, 400, c["muted"], "end")
                else:
                    out += _t(x + colw, yy, f"{p.impact:+.1f}", 22, 700, c["primary"] if p.impact > 0.05 else c["muted"], "end")
    fy = y + 104 + 15 * 46 + 10
    out += _t(48, fy, "Apps and points are this season, in this competition. Bench not shown.", 20, 300, c["muted"])
    if any(p.impact is not None for p in d.home_lineup + d.away_lineup):
        out += _t(48, fy + 26, "Impact: try points a game the model expects them to add over an average player in that shirt.", 20, 300, c["muted"])
        out += _t(48, fy + 50, "Kicker: took the most kicks in the team's last five matches.", 20, 300, c["muted"])
    return out


def _compact_form(y, d, c, theme):
    return _form_rows(48, y, d, c, theme)


def gameday_card(d: MatchCardData, theme="light") -> str:
    """Everything for game day on one tall image."""
    c = TOKENS[theme]
    w, h = 1080, 2760
    acc = accent_for(d.competition, c)
    parts = [_headline_svg(48, 190, d, c, 68, 76, 28, accent=acc)]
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
    return _frame(w, h, c, "".join(parts), d.source, f"Game day · {d.home} v {d.away}", acc)


def _xv_square(y, team, pl, title, c, colour, w=1080) -> str:
    """One team's XV, a single wide column (for the square split images)."""
    out = _section_title(y, title, c)
    out += f'<rect x="48" y="{y+44}" width="14" height="40" fill="{colour}"/>' + _t(76, y + 80, team, 40, 900, c["ink"], style="italic")
    has_imp = any(p.impact is not None for p in pl)
    cols = {"apps": 650, "points": 790, "impact": 984}
    hy = y + 124
    out += _t(48 + cols["apps"], hy, "Apps", 20, 300, c["muted"], "end") + _t(48 + cols["points"], hy, "Points", 20, 300, c["muted"], "end")
    if has_imp:
        out += _t(48 + cols["impact"], hy, "Impact", 20, 300, c["muted"], "end")
    for i, p in enumerate(pl[:15]):
        yy = hy + 44 + i * 44
        out += _t(48, yy, p.number, 22, 700, c["muted"]) + _t(92, yy, p.name, 28, 400, c["ink"])
        if p.kicker:
            out += _t(92 + 15 * len(p.name) + 14, yy, "kicker", 20, 300, c["muted"], style="italic")
        out += _t(48 + cols["apps"], yy, "–" if p.apps is None else p.apps, 26, 400, c["muted"], "end")
        out += _t(48 + cols["points"], yy, "–" if p.points is None else p.points, 26, 700 if p.points else 400,
                  c["ink"] if p.points else c["muted"], "end")
        if has_imp:
            if p.impact is None:
                out += _t(48 + cols["impact"], yy, "–", 26, 400, c["muted"], "end")
            else:
                out += _t(48 + cols["impact"], yy, f"{p.impact:+.1f}", 26, 700, c["primary"] if p.impact > 0.05 else c["muted"], "end")
    return out


def gameday_set(d: MatchCardData, theme="light") -> list[tuple[str, str]]:
    """The game-day card as four 1080x1080 images for a Bluesky post (it shows up to four).

    Each stands alone, and the first carries the whole story: headline, odds and likely margin.
    Returns ``[(name, svg)]``: prediction, context (form, head-to-head, strength), home XV, away XV.
    """
    c = TOKENS[theme]
    w = h = 1080
    title = f"Game day · {d.home} v {d.away}"
    acc = accent_for(d.competition, c)
    pred = [_headline_svg(48, 190, d, c, 68, 76, 28, accent=acc),
            _t(48, 350, f"{d.competition} · {d.kickoff}" + (f" · {d.venue}" if d.venue else ""), 26, 300, c["muted"]),
            _t(48, 400, f"Most likely score: {d.home} {d.home_mean:.0f} – {d.away_mean:.0f} {d.away}", 30, 700, c["ink"]),
            _section_title(490, "Chance of winning", c), _winbar(48, 580, 984, 56, d, c, 40)]
    fav = d.home if d.margin >= 0 else d.away
    pred += [_section_title(720, "Likely margin", c), _t(48, 790, f"{fav} by {abs(d.margin):.0f} points", 48, 900, c["ink"], style="italic"),
             _range(48 + 40, 860, 984 - 80, d, c), _t(48, 985, _range_text(d), 26, 400, c["ink"])]
    ctx = [_compact_form(140, d, c, theme), _section_title(470, "Team strength over the last 12 months", c),
           _strength_plot(d, c, 120, 840, 540, 900, 20)]
    xv = [_xv_square(140, d.home, d.home_lineup, d.lineup_title, c, d.home_colour),
          _xv_square(140, d.away, d.away_lineup, d.lineup_title, c, d.away_colour)]
    out = [("1-prediction", _frame(w, h, c, "".join(pred), d.source, title, acc)),
           ("2-context", _frame(w, h, c, "".join(ctx), d.source, title, acc))]
    for k, nm in enumerate(("3-home-xv", "4-away-xv")):
        extra = _t(48, 1000, "Apps and points: this season, this competition.", 20, 300, c["muted"])
        if any(p.impact is not None for p in d.home_lineup + d.away_lineup):
            extra += _t(48, 1024, "Impact: try points a game vs an average player in that shirt. Kicker: most recent kicks.", 20, 300, c["muted"])
        out.append((nm, _frame(w, h, c, xv[k] + extra, d.source, title, acc)))
    return out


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


def _mini_stats(y, d: MatchCardData, c, rows=3) -> str:
    out = ""
    for i, r in enumerate(d.stats[:rows]):
        yy = y + i * 40
        top = max(r.home, r.away, 1) 
        out += _t(540, yy, r.label, 22, 300, c["muted"], "middle")
        for side, v, col in (("h", r.home, d.home_colour), ("a", r.away, d.away_colour)):
            ln = 150 * v / top
            lead = v >= max(r.home, r.away)
            if side == "h":
                out += f'<rect x="{440-ln-60:.0f}" y="{yy-22}" width="{ln:.0f}" height="26" rx="3" fill="{col}" opacity="{1 if lead else .45}"/>'
                out += _t(48, yy + 2, r.fmt.format(v), 30, 900 if lead else 300, c["ink"], style="italic" if lead else "normal")
            else:
                out += f'<rect x="640" y="{yy-22}" width="{ln:.0f}" height="26" rx="3" fill="{col}" opacity="{1 if lead else .45}"/>'
                out += _t(1032, yy + 2, r.fmt.format(v), 30, 900 if lead else 300, c["ink"], "end", style="italic" if lead else "normal")
    return out


def evaluation_card(d: MatchCardData, theme="light") -> str:
    """Sunday-evening review: what the model said against what happened."""
    c = TOKENS[theme]
    w, h = 1080, 1350
    hs, as_ = d.result
    text, kind = _verdict(d)
    inner = _lines(48, 180, text, 64, 70, 30, fill=c["ink"], family=SERIF_, style="italic")
    # scoreboard
    inner += f'<circle cx="60" cy="338" r="12" fill="{d.home_colour}"/>' + _t(84, 346, d.home, 30, 700, c["ink"])
    inner += f'<circle cx="{1032-len(d.away)*17-30}" cy="338" r="12" fill="{d.away_colour}"/>' + _t(1032, 346, d.away, 30, 700, c["ink"], "end")
    inner += _t(48, 440, hs, 110, 900, c["ink"], style="italic") + _t(1032, 440, as_, 110, 900, c["ink"], "end", style="italic")
    inner += _t(540, 428, "–", 60, 300, c["muted"], "middle")
    inner += _t(540, 480, f"Model predicted {d.home_mean:.0f} – {d.away_mean:.0f}", 24, 300, c["muted"], "middle")
    # model said
    inner += _t(48, 540, "What the model said", 24, 300, c["muted"])
    inner += _winbar(48, 620, 984, 40, d, c, 32)
    # margin with actual result marked
    margin_actual = hs - as_
    inner += _t(48, 760, "Where the result landed (● predicted, ▼ actual)", 24, 300, c["muted"])
    inner += _range(88, 850, 904, d, c, 22)
    ax = 88 + (max(-40, min(40, margin_actual)) + 40) / 80 * 904
    inner += f'<path d="M{ax-12} 824 L{ax+12} 824 L{ax} 844 Z" fill="{c["ink"]}"/>'
    z = abs(margin_actual - d.margin) / d.margin_sd
    where = "inside the middle half of likely results" if z <= .674 else "inside the nine-in-ten range" if z <= 1.645 else "outside the nine-in-ten range"
    inner += _t(48, 995, f"The margin ({d.home if margin_actual>=0 else d.away} by {abs(margin_actual)}) landed {where}.", 26, 400, c["ink"])
    if d.stats:
        inner += _t(48, 1050, "How the points came", 24, 300, c["muted"])
        inner += _mini_stats(1100, d, c)
    y = 1222
    if d.season_record:
        k, n = d.season_record
        inner += _t(48, y, f"Model this season: {k} of {n} winners called ({100*k/n:.0f}%)", 26, 700, c["ink"])
    for i, st in enumerate(d.standouts[:2]):
        inner += _t(48, y + 32 + i * 26, f"{st.name} ({st.team}): {st.text}", 22, 300, c["muted"])
    return _frame(w, h, c, inner, d.source, f"Match review · {d.home} v {d.away}", accent_for(d.competition, c))
