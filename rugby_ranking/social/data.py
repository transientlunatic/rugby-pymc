"""Build card data from a Rugby-Data checkout and the rating forecaster.

Everything here is derived from the match files: forecasts come from
``RatingForecaster`` fitted only on matches before kick-off, form and
head-to-head from the played matches, lineups from the team's last starting XV
(or the announced one, when the file has it), apps and points from scoring events.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import pandas as pd

from rugby_ranking.forecast.base import FIXTURE_COLUMNS
from rugby_ranking.forecast.rating import RatingForecaster
from rugby_ranking.forecast.store import MatchStore, utc
from rugby_ranking.social.league import RoundRow, TableRow
from rugby_ranking.social.cards import (
    FormResult, MatchCardData, Player, Standout, StatRow, StrengthSeries,
)

POSITIONS = ["Loosehead prop", "Hooker", "Tighthead prop", "Lock", "Lock", "Blindside flanker", "Openside flanker",
             "Number 8", "Scrum-half", "Fly-half", "Left wing", "Inside centre", "Outside centre", "Right wing", "Full-back"]

# (primary, alternative) rugby colours, chosen to read on the Kentigern light and dark grounds
COLOURS = {
    # Each club's recognisable kit colour. Ulster is red (never orange, which is politically loaded there);
    # Edinburgh is orange. The second colour is used when the two sides would otherwise look alike.
    "Leinster Rugby": ("#1f4fb8", "#5aa0ff"), "Munster Rugby": ("#c8202a", "#e8a100"), "Ulster Rugby": ("#d12a35", "#8f1d2c"),
    "Connacht Rugby": ("#1f8a4c", "#5ccf85"), "Edinburgh Rugby": ("#e5732b", "#f2a05a"), "Glasgow Warriors": ("#1b2a6b", "#3f8fd2"),
    "Cardiff Rugby": ("#2a8fd6", "#6fb6ff"), "Ospreys": ("#6b6b6b", "#a1a69c"), "Scarlets": ("#d11f3a", "#e8a100"),
    "Dragons RFC": ("#d4a000", "#1f8a4c"), "Benetton Rugby": ("#2f9e44", "#8fd14f"), "Zebre Parma": ("#2a2a2a", "#a1a69c"),
    "Bulls": ("#1e5bd6", "#5aa0ff"), "Stormers": ("#2b3f8f", "#5aa0ff"), "Sharks": ("#5a5a5a", "#a1a69c"), "Lions": ("#c8202a", "#e8a100"),
}
DEFAULT_COLOURS = ("#2d6a7f", "#c59565")


def display_name(team: str) -> str:
    return team.removesuffix(" Rugby").removesuffix(" RFC")


def code(team: str) -> str:
    return display_name(team).replace(" ", "")[:3].upper()


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def team_colours(home: str, away: str) -> tuple[str, str]:
    """Kit colours for the two sides; if they look alike, take the most distinct pairing of primaries and alternatives."""
    hp, ha = COLOURS.get(home, DEFAULT_COLOURS)
    ap, aa = COLOURS.get(away, DEFAULT_COLOURS)

    def dist(x, y):
        return sqrt(sum((p - q) ** 2 for p, q in zip(_rgb(x), _rgb(y))))

    if dist(hp, ap) >= 120:
        return hp, ap
    return max(((h, a) for h in (hp, ha) for a in (ap, aa)), key=lambda pair: dist(*pair) - (0 if pair[0] == hp else 25))


class SocialData:
    """Data adapter for one competition season."""

    def __init__(self, data_dir, competition: str = "celtic", season: str = "2026-2027", store: MatchStore | None = None,
                 checkpoint_dir=None):
        self.store = store or MatchStore.from_data_dir(data_dir)
        self.competition, self.season = competition, season
        m = self.store.matches
        self.league = m[(m["competition"] == competition) & (m["season"] == season)].reset_index(drop=True)
        self._md = {x.match_id: x for x in self.store._dataset.matches}
        self.player_impact = None
        if checkpoint_dir:
            from rugby_ranking.social.impact import PlayerImpact
            self.player_impact = PlayerImpact(checkpoint_dir, [x for x in self._md.values() if x.is_played])
        self._fc_cache: dict[pd.Timestamp, RatingForecaster] = {}
        self.estimated_bonus: set[str] = set()  # matches whose try bonus was estimated (events incomplete)

    # -- model -----------------------------------------------------------
    def forecaster_at(self, as_of) -> RatingForecaster:
        as_of = utc(as_of)
        if as_of not in self._fc_cache:
            fc = RatingForecaster()
            fc.fit(self.store.history(as_of))
            self._fc_cache[as_of] = fc
        return self._fc_cache[as_of]

    def forecast(self, row):
        fx = pd.DataFrame([row])[list(FIXTURE_COLUMNS)]
        return self.forecaster_at(row["date"]).predict(fx)[0]

    def strength_series(self, team: str, as_of, months: int = 12) -> StrengthSeries:
        end = utc(as_of)
        pts = [end - pd.DateOffset(months=k) for k in range(months - 1, -1, -1)]
        fc, means, sds, labels = RatingForecaster(), [], [], []
        for t in pts:
            fc.fit(self.store.history(t))
            r = fc.ratings(as_of=t)
            row = r[r["team"] == team]
            means.append(float(row["rating"].iloc[0]) if len(row) else 0.0)
            sds.append(float(row["sd"].iloc[0]) if len(row) else 14.0)
            labels.append(t.strftime("%b"))
        return StrengthSeries(labels, means, sds)

    def strengths(self, as_of, months: int = 12) -> dict[str, list[float]]:
        """Monthly rating for every team: one forecaster stepped through the month-ends."""
        end = utc(as_of)
        fc, out = RatingForecaster(), {}
        for k in range(months - 1, -1, -1):
            t = end - pd.DateOffset(months=k)
            fc.fit(self.store.history(t))
            for _, r in fc.ratings(as_of=t).iterrows():
                out.setdefault(r["team"], []).append(float(r["rating"]))
        return out

    # -- history ---------------------------------------------------------
    def _played_before(self, as_of, team=None):
        m = self.store.matches
        m = m[(m["date"] < utc(as_of)) & m["home_score"].notna()]
        if team:
            m = m[(m["home_team"] == team) | (m["away_team"] == team)]
        return m.sort_values("date")

    def form(self, team: str, as_of, n=5) -> list[FormResult]:
        out = []
        for r in self._played_before(as_of, team).tail(n).itertuples():
            home = r.home_team == team
            opp = r.away_team if home else r.home_team
            sc, co = (r.home_score, r.away_score) if home else (r.away_score, r.home_score)
            out.append(FormResult(code(opp), int(sc), int(co), home))
        return out

    def meetings(self, home: str, away: str, as_of, n=5) -> list[FormResult]:
        m = self._played_before(as_of)
        m = m[((m["home_team"] == home) & (m["away_team"] == away)) | ((m["home_team"] == away) & (m["away_team"] == home))]
        out = []
        for r in m.tail(n).itertuples():
            at_home = r.home_team == home
            sc, co = (r.home_score, r.away_score) if at_home else (r.away_score, r.home_score)
            out.append(FormResult(code(away), int(sc), int(co), at_home, label=r.date.strftime("%b ’%y")))
        return out

    # -- players ---------------------------------------------------------
    def _season_matches(self, team, before):
        return [self._md[i] for i in self.league[(self.league["date"] < utc(before)) & self.league["home_score"].notna()
                & ((self.league["home_team"] == team) | (self.league["away_team"] == team))]["match_id"]]

    def lineup(self, team: str, match_row) -> tuple[list[Player], str]:
        """Announced XV if the fixture has one, otherwise the team's last starting XV."""
        md = self._md[match_row["match_id"]]
        lu = md.home_lineup if md.home_team == team else md.away_lineup
        title = "Starting XV"
        past = self._season_matches(team, match_row["date"])
        if not lu and past:
            last = past[-1]
            lu = last.home_lineup if last.home_team == team else last.away_lineup
            title = "Last match's starting XV (team news not yet out)"
        apps, pts = {}, {}
        for m in past:
            side_lu, scores = (m.home_lineup, m.home_scores) if m.home_team == team else (m.away_lineup, m.away_scores)
            for pl in side_lu.values():
                apps[pl["name"]] = apps.get(pl["name"], 0) + 1
            for e in scores:
                if e.get("player"):
                    pts[e["player"]] = pts.get(e["player"], 0) + int(e.get("value", 0))
        kick_pts = {}
        for m in past[-5:]:
            for e in (m.home_scores if m.home_team == team else m.away_scores):
                if e.get("player") and e.get("type") in ("Conversion", "Penalty", "Drop goal", "Drop Goal"):
                    kick_pts[e["player"]] = kick_pts.get(e["player"], 0) + int(e.get("value", 0))
        starters = {pl["name"] for pl in (lu or {}).values() if str(pl.get("name"))}
        kicker = max((n for n in kick_pts if n in starters), key=kick_pts.get, default=None)
        players = []
        for num in range(1, 16):
            pl = lu.get(str(num)) if lu else None
            if pl:
                imp = None
                players.append(Player(num, POSITIONS[num - 1], pl["name"], apps=apps.get(pl["name"], 0), points=pts.get(pl["name"], 0),
                                      kicker=pl["name"] == kicker, impact=None))
        if self.player_impact:
            imps = self.player_impact.impacts([(p.name, p.number) for p in players])
            for p in players:
                p.impact = imps[p.number].mean if p.number in imps else None
        return players, title

    def standouts(self, match_row, n=3) -> list[Standout]:
        md = self._md[match_row["match_id"]]
        tot = {}
        for team, scores in ((md.home_team, md.home_scores), (md.away_team, md.away_scores)):
            for e in scores:
                if e.get("player") and e.get("value"):
                    k = (e["player"], team)
                    t = tot.setdefault(k, dict(points=0, tries=0))
                    t["points"] += int(e["value"])
                    t["tries"] += e["type"] == "Try"
        out = []
        for (name, team), t in sorted(tot.items(), key=lambda kv: -kv[1]["points"])[:n]:
            bits = ([f"{t['tries']} {'try' if t['tries'] == 1 else 'tries'}"] if t["tries"] else []) + [f"{t['points']} points"]
            out.append(Standout(name, display_name(team), ", ".join(bits)))
        return out

    def match_stats(self, md) -> list[StatRow]:
        def count(scores, kind):
            return sum(1 for e in scores if e.get("type") == kind)
        rows = [("Tries", "Try"), ("Conversions", "Conversion"), ("Penalty goals", "Penalty")]
        return [StatRow(lab, count(md.home_scores, k), count(md.away_scores, k)) for lab, k in rows]

    def season_record(self, up_to) -> tuple[int, int]:
        """(winners called, matches) in this league season, each forecast made before kick-off."""
        m = self.league[(self.league["date"] <= utc(up_to)) & self.league["home_score"].notna()]
        hits = n = 0
        for _, r in m.iterrows():
            f = self.forecast(r)
            if r["home_score"] == r["away_score"]:
                continue
            n += 1
            hits += (f.home_win_prob > f.away_win_prob) == (r["home_score"] > r["away_score"])
        return hits, n

    # -- cards -----------------------------------------------------------
    def match_card(self, match_id: str, with_lineups=True, with_strength=True) -> MatchCardData:
        row = self.league[self.league["match_id"] == match_id].iloc[0]
        md = self._md[match_id]
        f = self.forecast(row)
        hc, ac = team_colours(row["home_team"], row["away_team"])
        h, a = row["home_team"], row["away_team"]
        d = MatchCardData.from_forecast(
            f, home=display_name(h), away=display_name(a),
            competition=f"{self.competition.upper() if self.competition != 'celtic' else 'URC'} · Round {md.round}",
            kickoff=row["date"].strftime("%a %-d %b · %H:%M"), venue=md.stadium or "",
            home_colour=hc, away_colour=ac,
            home_form=self.form(h, row["date"]), away_form=self.form(a, row["date"]),
            meetings=self.meetings(h, a, row["date"]),
        )
        if with_strength:
            d.home_strength = self.strength_series(h, row["date"])
            d.away_strength = self.strength_series(a, row["date"])
        if with_lineups:
            d.home_lineup, d.lineup_title = self.lineup(h, row)
            d.away_lineup, _ = self.lineup(a, row)
        if pd.notna(row["home_score"]):
            d.result = (int(row["home_score"]), int(row["away_score"]))
            d.season_record = self.season_record(row["date"])
            d.standouts = self.standouts(row)
            d.stats = self.match_stats(md)
        return d

    # -- league-wide ---------------------------------------------------------
    def round_rows(self, rnd: int) -> list[RoundRow]:
        ids = [i for i, m in self._md.items() if m.competition == self.competition and m.season == self.season
               and m.round == rnd and m.round_type == "league"]
        rows = []
        for _, r in self.league[self.league["match_id"].isin(ids)].sort_values("date").iterrows():
            f = self.forecast(r)
            hc, ac = team_colours(r["home_team"], r["away_team"])
            rows.append(RoundRow(display_name(r["home_team"]), display_name(r["away_team"]), r["date"].strftime("%a %-d %b · %H:%M"),
                                 f.home_win_prob, f.draw_prob, hc, ac,
                                 (int(r["home_score"]), int(r["away_score"])) if pd.notna(r["home_score"]) else None))
        return rows

    def table(self, upto_round: int) -> list[TableRow]:
        def build(max_round):
            t = {}
            for i, m in self._md.items():
                if not (m.competition == self.competition and m.season == self.season and m.round_type == "league"
                        and m.is_played and m.round <= max_round):
                    continue
                for team, sc, op, scores in ((m.home_team, m.home_score, m.away_score, m.home_scores), (m.away_team, m.away_score, m.home_score, m.away_scores)):
                    r = t.setdefault(team, dict(p=0, w=0, d=0, l=0, diff=0, pts=0))
                    r["p"] += 1
                    r["diff"] += sc - op
                    tries = sum(1 for e in scores if e.get("type") in ("Try", "Penalty Try"))
                    if not scores and sc:
                        # no scoring events at all: infer tries from the score (about 7 points a try)
                        tries = round(sc / 7)
                        self.estimated_bonus.add(m.match_id)
                    r["pts"] += (4 if sc > op else 2 if sc == op else 0) + (tries >= 4) + (sc < op and op - sc <= 7)
                    r["w"] += sc > op; r["d"] += sc == op; r["l"] += sc < op
            return sorted(t.items(), key=lambda kv: (-kv[1]["pts"], -kv[1]["w"], -kv[1]["diff"]))
        now, prev = build(upto_round), build(upto_round - 1)
        prev_pos = {k: i for i, (k, _) in enumerate(prev)}
        last = max(m.date for m in self._md.values() if m.competition == self.competition and m.season == self.season
                   and m.round_type == "league" and m.is_played and m.round <= upto_round)
        st = self.strengths(last)
        return [TableRow(display_name(k), v["p"], v["w"], v["d"], v["l"], v["diff"], v["pts"],
                         prev_pos[k] - i if k in prev_pos else 0,
                         st.get(k) if len(st.get(k, [])) == 12 else None) for i, (k, v) in enumerate(now)]

    def latest_round(self) -> int:
        return max(m.round for m in self._md.values() if m.competition == self.competition and m.season == self.season
                   and m.round_type == "league" and m.is_played)
