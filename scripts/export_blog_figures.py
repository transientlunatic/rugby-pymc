"""Export the data behind the match, position and player figures in the blog's rugby post.

Reads the Rugby-Data match files (no model needed) and writes four files to ``<out-dir>/rugby-figures/``:

* ``trends.json``    -- per competition and season: home win rate, points, tries, kicks, cards and attendance.
* ``positions.json`` -- tries and goal-kicking by jersey number.
* ``players.json``   -- one row per player: scoring totals and how the team did while they were on the pitch.
* ``careers.json``   -- by position group: how long players keep appearing, and minutes by career year.

    python scripts/export_blog_figures.py --data-dir ../Rugby-Data/json --out-dir ../blog/assets/data

Run it after Rugby-Data changes, together with ``export_player_careers.py``, whose definitions of scoring events,
playing stints and international competitions it shares.

All intervals are 90% credible intervals.  Rates use conjugate posteriors in the figures themselves; the two
quantities that need more than that (career survival and the per-player on-pitch ratios) are computed here.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import random

from export_player_careers import (GROUPS, INTERNATIONAL, INVITATIONAL, MIN_MINUTES, POINTS, blank, is_national_side,
                                   events_reconcile, load_matches, resolver, season, stints, subs_known,
                                   unattributed_conversions)

CALENDAR_YEAR = {"super-rugby"}  # played February to August, so not split at July
TREND_COMPS = ["celtic", "premiership", "top14", "pro-d2", "super-rugby", "euro-champions", "international"]
FIRST_TREND_SEASON = 1995
MIN_CARD_LINEUPS = 10
# Many sources leave cards out, so only use a competition-season where this share of lineups records one.
MIN_CARDED_SHARE = 0.6
# A competition-season "logs misses" if at least this share of its recorded goal kicks are misses.
MIN_MISS_SHARE = 0.05
# Gamma prior on each on-pitch ratio, worth this many points, and the clumping of points into scores.
PRIOR_POINTS, CLUMP = 600.0, 4.0
POSITION_GROUPS = {"Prop": "Front row", "Hooker": "Front row", "Lock": "Second row", "Flanker": "Back row",
                   "Number 8": "Back row", "Scrum-half": "Half-backs", "Fly-half": "Half-backs", "Centre": "Centres",
                   "Wing": "Back three", "Full-back": "Back three"}
MIN_SEASON_MINUTES, MIN_AT_RISK = 160, 50
# Leave a season out of the minutes panel if more of its appearances than this lack substitution times.
MAX_UNTIMED_SHARE = 0.2
# A competition-season is "covered" if this share of its matches has lineups.  A debut only counts as one if every
# competition the player first appears in had been covered for WASHOUT seasons already.
COVERED_SHARE, WASHOUT = 0.5, 2
HORIZON = 20
TRY_TYPES = ("try", "penalty try")


def kind(event: dict) -> str:
    return event["type"].lower()


def competition(comp: str) -> str:
    return "international" if INTERNATIONAL.search(comp) else comp


def build_trends(matches: list) -> list[dict]:
    cells = collections.defaultdict(lambda: collections.defaultdict(float))
    for comp, m in matches:
        c = competition(comp)
        s = int(m["date"][:4]) if c in CALENDAR_YEAR else season(m["date"])
        if c not in TREND_COMPS or s < FIRST_TREND_SEASON:
            continue
        t = cells[c, s]
        h, a = m["home"]["score"], m["away"]["score"]
        t["n"] += 1
        t["hw"] += (h > a) + 0.5 * (h == a)
        t["pts"] += h + a
        t["pts2"] += (h + a) ** 2
        if m.get("attendance"):
            t["natt"] += 1
            t["att"] += m["attendance"]
            t["att2"] += m["attendance"] ** 2
        if events_reconcile(m):
            t["ne"] += 1
            for side in ("home", "away"):
                for e in m[side]["scores"]:
                    key = {"try": "tries", "penalty try": "tries", "penalty": "pens", "drop goal": "drops"}.get(kind(e))
                    if key:
                        t[key] += 1
        if m["home"].get("lineup") and m["away"].get("lineup"):
            t["nl"] += 1
            t["carded"] += any(p.get("yellows") or p.get("reds")
                               for side in ("home", "away") for p in m[side]["lineup"].values())
            for side in ("home", "away"):
                for p in m[side]["lineup"].values():
                    t["yel"] += len(p.get("yellows") or [])
                    t["red"] += len(p.get("reds") or [])
    out = []
    for (c, s), t in sorted(cells.items()):
        cards = t["nl"] >= MIN_CARD_LINEUPS and t["carded"] >= MIN_CARDED_SHARE * t["nl"]
        out.append({
            "c": c, "s": s, "n": int(t["n"]), "ne": int(t["ne"]), "nl": int(t["nl"]), "natt": int(t["natt"]),
            "hw": t["hw"], "pts": t["pts"], "pts2": t["pts2"],
            "att": int(t["att"]), "att2": int(t["att2"]),
            "tries": int(t["tries"]), "pens": int(t["pens"]), "drops": int(t["drops"]),
            "yel": int(t["yel"]) if cards else None, "red": int(t["red"]) if cards else None,
        })
    return out


def miss_logging(matches: list) -> set:
    """Competition-seasons whose sources record missed kicks, so a success rate means something."""
    made, missed = collections.Counter(), collections.Counter()
    for comp, m in matches:
        if not events_reconcile(m):
            continue
        key = comp, season(m["date"])
        for side in ("home", "away"):
            for e in m[side]["scores"]:
                if kind(e) in ("conversion", "penalty"):
                    made[key] += 1
                elif kind(e) in ("missed conversion", "missed penalty"):
                    missed[key] += 1
    return {k for k in made if missed[k] / (made[k] + missed[k]) >= MIN_MISS_SHARE}


def scoring_profile(matches: list) -> list[float]:
    """Share of all points scored by the end of each minute."""
    per_minute = [0.0] * 81
    for _, m in matches:
        if events_reconcile(m):
            for side in ("home", "away"):
                for e in m[side]["scores"]:
                    minute = e.get("minute") or 0
                    if 1 <= minute <= 80:
                        per_minute[minute] += POINTS.get(kind(e), 0)
    total = sum(per_minute) or 1.0
    return [0.0] + list(itertools.accumulate(p / total for p in per_minute[1:]))


def on_pitch(minute: int, spells: list[tuple[int, int]]) -> bool:
    return any(a <= minute <= b for a, b in spells)


def build_players(matches: list) -> tuple[list, list, int]:
    """Player rows, jersey-number rows and the number of matches used."""
    used = [(c, m) for c, m in matches
            if events_reconcile(m) and m["home"].get("lineup") and m["away"].get("lineup")
            and subs_known(m) and not blank(m["home"]["team"]) and not blank(m["away"]["team"])]
    logs_misses = miss_logging(matches)
    cum = scoring_profile(matches)

    baseline = collections.defaultdict(lambda: [0, 0, 0])  # team-season: points for, against, matches
    for _, m in matches:
        if events_reconcile(m):
            for a, b in (("home", "away"), ("away", "home")):
                row = baseline[m[a]["team"], season(m["date"])]
                row[0] += m[a]["score"]
                row[1] += m[b]["score"]
                row[2] += 1

    totals = collections.defaultdict(collections.Counter)
    jerseys = collections.defaultdict(collections.Counter)
    teams = collections.defaultdict(collections.Counter)
    nations = collections.defaultdict(collections.Counter)
    seasons = collections.defaultdict(set)
    positions = collections.defaultdict(collections.Counter)
    for comp, m in used:
        s = season(m["date"])
        kicks_logged = (comp, s) in logs_misses
        for side, other in (("home", "away"), ("away", "home")):
            team, lineup = m[side]["team"], m[side]["lineup"]
            resolve = resolver(lineup)
            events = m[side]["scores"]
            clean = all(resolve(e["player"]) for e in events if e.get("player") and kind(e) != "penalty try")
            spells = {int(j): stints(p) for j, p in lineup.items()}
            names = collections.defaultdict(list)
            for j, p in lineup.items():
                names[p["name"]].append(int(j))
            points_for, points_against, games = baseline[team, s]
            for jersey, p in lineup.items():
                j, name = int(jersey), p["name"]
                minutes = sum(b - a for a, b in spells[j])
                if minutes <= 0:
                    continue
                row = totals[name]
                row["apps"] += 1
                row["mins"] += minutes
                jerseys[name][j] += minutes
                if competition(comp) == "international":
                    if is_national_side(team):
                        nations[name][team] += 1
                elif team not in INVITATIONAL:
                    teams[name][team] += 1
                seasons[name].add(s)
                if clean:
                    row["cmins"] += minutes
                    positions[j]["mins"] += minutes
                if games >= 5:
                    share = sum(cum[min(b, 80)] - cum[min(a, 80)] for a, b in spells[j])
                    row["exf"] += points_for / games * share
                    row["exa"] += points_against / games * share
                    row["ptf"] += sum(POINTS.get(kind(e), 0) for e in events
                                      if on_pitch(e.get("minute") or 0, spells[j]))
                    row["pta"] += sum(POINTS.get(kind(e), 0) for e in m[other]["scores"]
                                      if on_pitch(e.get("minute") or 0, spells[j]))
            if not clean:
                continue
            skip = {"penalty try"}
            if unattributed_conversions(events, lineup):
                skip |= {"conversion", "missed conversion"}
            for e in events:
                who = resolve(e.get("player") or "")
                if not who or kind(e) in skip:
                    continue
                numbers = names[who]
                j = next((n for n in numbers if on_pitch(e.get("minute") or 0, spells[n])), numbers[0])
                key = {"try": "tries", "conversion": "conv", "penalty": "pen", "drop goal": "dg"}.get(kind(e))
                if key:
                    totals[who][key] += 1
                    positions[j][key] += 1
                if kicks_logged and kind(e) in ("conversion", "missed conversion"):
                    positions[j]["conv_n"] += 1
                    positions[j]["conv_k"] += kind(e) == "conversion"
                if kicks_logged and kind(e) in ("penalty", "missed penalty"):
                    positions[j]["pen_n"] += 1
                    positions[j]["pen_k"] += kind(e) == "penalty"

    players = []
    for name, row in totals.items():
        club = teams[name] or nations[name]  # a country only for players with no club matches
        if row["mins"] < MIN_MINUTES or not club:
            continue
        j = jerseys[name].most_common(1)[0][0]
        attack = (PRIOR_POINTS + row["ptf"]) / (PRIOR_POINTS + row["exf"])
        defence = (PRIOR_POINTS + row["pta"]) / (PRIOR_POINTS + row["exa"])
        spread = math.hypot(attack * math.sqrt(CLUMP / (PRIOR_POINTS + row["ptf"])),
                            defence * math.sqrt(CLUMP / (PRIOR_POINTS + row["pta"])))
        players.append([
            name, club.most_common(1)[0][0], GROUPS.get(j, "Bench"), row["apps"], row["mins"],
            row["cmins"], row["tries"], row["conv"], row["pen"], row["dg"], max(seasons[name]),
            round(attack - 1, 4), round(defence - 1, 4), round(attack - defence, 4), round(1.645 * spread, 4),
        ])
    players.sort(key=lambda r: r[0])

    keys = ["mins", "tries", "conv_k", "conv_n", "pen_k", "pen_n"]
    by_jersey = [{"j": j, **{k: positions[j][k] for k in keys}} for j in range(1, 16)]
    return players, by_jersey, len(used)


def quantile(values: list[float], q: float) -> float:
    return values[min(len(values) - 1, int(q * len(values)))]


def survival(lengths: list[tuple[int, bool]], draws: int = 2000, horizon: int = HORIZON, seed: int = 1) -> list[list]:
    """Discrete-time survival with a flat Beta(1,1) prior on each season's chance of stopping.

    ``lengths`` holds ``(seasons spanned, still active)``.  Returns ``[n, mean, low, high, at_risk]`` rows.
    """
    rng = random.Random(seed)
    curve = [1.0] * draws
    out = [[0, 1.0, 1.0, 1.0, len(lengths)]]
    for k in range(1, horizon + 1):
        # seen for k seasons and observed long enough to know whether a (k+1)th followed
        at_risk = sum(1 for n, active in lengths if n > k or (n == k and not active))
        stopped = sum(1 for n, active in lengths if n == k and not active)
        if at_risk < MIN_AT_RISK:
            break
        curve = [c * (1 - rng.betavariate(1 + stopped, 1 + at_risk - stopped)) for c in curve]
        ordered = sorted(curve)
        out.append([k, round(sum(curve) / draws, 4), round(quantile(ordered, 0.05), 4),
                    round(quantile(ordered, 0.95), 4), at_risk])
    return out


def lineup_coverage(matches: list) -> dict:
    """``competition -> set of seasons`` in which enough matches have lineups to see who was playing."""
    cells = collections.defaultdict(lambda: [0, 0])
    for comp, m in matches:
        cell = cells[competition(comp), season(m["date"])]
        cell[0] += 1
        cell[1] += bool(m["home"].get("lineup") and m["away"].get("lineup"))
    covered = collections.defaultdict(set)
    for (comp, s), (n, with_lineups) in cells.items():
        if with_lineups >= COVERED_SHARE * n:
            covered[comp].add(s)
    return covered


def continuous_from(seasons: set) -> int | None:
    """First season of the latest unbroken run of covered seasons, bridging single missing years."""
    if not seasons:
        return None
    start = max(seasons)
    while start - 1 in seasons or start - 2 in seasons:
        start -= 1 if start - 1 in seasons else 2
    return start


def build_careers(matches: list) -> dict:
    """Career lengths and minutes, allowing for careers cut off at either end of the data.

    At the start, only players whose debut is observed are used (see ``WASHOUT``).  At the end, a player is
    censored, not counted as stopped, if they were seen in the latest two seasons or if the competitions they
    last played in have no lineups for the following two.
    """
    minutes = collections.defaultdict(collections.Counter)  # name -> season -> minutes
    jerseys = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(lambda: collections.defaultdict(set))  # name -> season -> competitions
    appearances, untimed = collections.Counter(), collections.Counter()  # (name, season) -> matches
    for comp, m in matches:
        timed, s = subs_known(m), season(m["date"])
        for side in ("home", "away"):
            for jersey, p in (m[side].get("lineup") or {}).items():
                # includes replacements whose minutes are unknown
                if not timed or stints(p):
                    seen[p["name"]][s].add(competition(comp))
                played = sum(b - a for a, b in stints(p))
                if played > 0:
                    appearances[p["name"], s] += 1
                    untimed[p["name"], s] += not timed
                    minutes[p["name"]][s] += played
                    jerseys[p["name"]][int(jersey)] += played
    latest = max(season(m["date"]) for _, m in matches)
    covered = lineup_coverage(matches)
    starts = {c: continuous_from(v) for c, v in covered.items()}

    groups = collections.defaultdict(list)
    for name, by_season in minutes.items():
        group = POSITION_GROUPS.get(GROUPS.get(jerseys[name].most_common(1)[0][0]))
        full = sorted(s for s, v in by_season.items() if v >= MIN_SEASON_MINUTES)
        if not group or not full:
            continue
        debut = min(seen[name])
        if any(starts.get(c) is None or debut < starts[c] + WASHOUT for c in seen[name][debut]):
            continue
        first, last = full[0], full[-1]
        final = max(seen[name])
        unobservable = not any(s in covered[c] for c in seen[name][final] for s in (final + 1, final + 2))
        censored = final >= latest - 1 or unobservable
        groups[group].append((last - first + 1, censored, {s - first: by_season[s] for s in full
                                                       if untimed[name, s] <= MAX_UNTIMED_SHARE * appearances[name, s]}))

    order = ["Front row", "Second row", "Back row", "Half-backs", "Centres", "Back three"]
    out = {"latest": latest, "washout": WASHOUT,
           "starts": {c: s for c, s in sorted(starts.items()) if s is not None}, "groups": []}
    for g in order:
        careers = groups[g]
        by_year = []
        for y in range(HORIZON):
            v = [c[2][y] for c in careers if y in c[2]]
            if len(v) >= 60:
                mean = sum(v) / len(v)
                sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1))
                by_year.append([y + 1, round(mean), round(1.645 * sd / math.sqrt(len(v))), len(v)])
        out["groups"].append({"g": g, "n": len(careers), "survival": survival([c[:2] for c in careers]),
                              "minutes": by_year})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../Rugby-Data/json")
    ap.add_argument("--out-dir", default="../blog/assets/data")
    args = ap.parse_args()
    out = os.path.join(args.out_dir, "rugby-figures")
    os.makedirs(out, exist_ok=True)

    matches = list(load_matches(args.data_dir))
    players, positions, used = build_players(matches)
    files = {
        "trends": {"latest": max(season(m["date"]) for _, m in matches), "rows": build_trends(matches)},
        "positions": {"matches": used, "rows": positions},
        "players": {"matches": used, "fields": ["name", "team", "pos", "apps", "mins", "cmins", "tries", "conv",
                                                "pen", "drop", "last", "attack", "defence", "net", "net_half"],
                    "rows": players},
        "careers": build_careers(matches),
    }
    for name, data in files.items():
        path = os.path.join(out, f"{name}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, separators=(",", ":"), ensure_ascii=False)
        print(f"{path}: {os.path.getsize(path) / 1000:.0f} kB")
    print(f"{len(matches)} matches, {used} with lineups and reconciled scoring, {len(players)} players")


if __name__ == "__main__":
    main()
