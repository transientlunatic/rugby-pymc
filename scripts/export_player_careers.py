"""Export every player's career for the blog's career figure.

Reads the Rugby-Data match files (lineups and scoring events, no model needed) and writes

* ``players-index.json``  -- one row per player for the search box: name, slug, clubs, country, position, years, apps
                             (matches played).
* ``players-featured.json`` -- the slugs of the careers embedded for instant loading (see ``FEATURED``).
* ``players/<slug>.json`` -- one file per player: every appearance, with minutes, scores and the result.  A replacement
                             who did not come on is left out.  Where a side's substitutions are not recorded, the bench is
                             kept with ``played = 0``: named in the matchday squad, not known to have played.

    python scripts/export_player_careers.py --data-dir ../Rugby-Data/json --out-dir ../blog/assets/data

A player is identified by name only (two players with one name are merged), and only matches with a lineup are
included.  Scoring is taken from matches whose events add up to the final score, with surname-only scorers resolved
against that side's lineup when the surname is unique; other matches carry ``ev = 0`` and no scores.  Missed kicks are
only logged by some sources, so kick success is only meaningful where misses appear at all (the figure checks).

Per-player files use a compact row per match, with the keys listed in ``FIELDS``, so each is a few kB when gzipped.
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import re
import unicodedata

# Loaded from its file: these exports need no model, and importing the package would need pymc.
_spec = importlib.util.spec_from_file_location(
    "rugby_nations", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rugby_ranking", "nations.py"))
_nations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_nations)
INVITATIONAL, is_national_side, is_second_side = (
    _nations.INVITATIONAL, _nations.is_national_side, _nations.is_second_side)

POINTS = {"try": 5, "conversion": 2, "penalty": 3, "drop goal": 3, "penalty try": 7}
# Competitions played by representative sides.  A nation missing from here is shown as one of the player's clubs.
INTERNATIONAL = re.compile(
    r"(internationals|six-nations|rugby-championship|tri-nations|rugby-world-cup|home-nations|five-nations|"
    r"four-nations|autumn-nations|nations-championship|nations-cup|tbilisi-cup|rugby-europe-championship|"
    r"americas-rugby-championship)"
)
GROUPS = {1: "Prop", 2: "Hooker", 3: "Prop", 4: "Lock", 5: "Lock", 6: "Flanker", 7: "Flanker", 8: "Number 8",
          9: "Scrum-half", 10: "Fly-half", 11: "Wing", 12: "Centre", 13: "Centre", 14: "Wing", 15: "Full-back"}
FIELDS = ["date", "team", "opp", "home", "intl", "jersey", "minutes", "ev", "tries", "conv", "conv_miss", "pen",
          "pen_miss", "drop", "yellow", "red", "pf", "pa", "played"]
FEATURED = [
    "Antoine Dupont", "Finn Russell", "Owen Farrell", "Stuart Hogg", "Duhan van der Merwe", "Tommy Freeman",
    "Maro Itoje", "Johnny Sexton", "Ardie Savea", "Damian Penaud", "Louis Bielle-Biarrey", "Handré Pollard",
    "Cheslin Kolbe", "Siya Kolisi", "Marcus Smith", "Ellis Genge", "Josh van der Flier", "Garry Ringrose",
    "Blair Kinghorn", "Jamison Gibson-Park", "Caelan Doris", "Thomas Ramos", "Romain Ntamack", "Jordie Barrett",
    "Beauden Barrett", "Richie Mo'unga", "Eben Etzebeth", "Tadhg Furlong", "Pieter-Steph du Toit", "Jonny May",
    "Sam Underhill", "Dan Biggar", "George North", "Alun Wyn Jones", "Sam Warburton", "Jonny Wilkinson",
]
MIN_MINUTES = 1500


def season(date: str) -> int:
    y, m = int(date[:4]), int(date[5:7])
    return y if m >= 7 else y - 1


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def stints(player: dict) -> list[tuple[int, int]]:
    on, off = sorted(player.get("on") or []), sorted(player.get("off") or [])
    out = []
    for a in on:
        b = next((x for x in off if x >= a), 80)
        if b in off:
            off.remove(b)
        out.append((a, min(b, 80)))
    return out


def subs_known(match: dict) -> bool:
    """Whether the lineups record substitutions.  Without them every starter appears to play 80 minutes."""
    return any(a > 0 or b < 80 for side in ("home", "away")
               for p in (match[side].get("lineup") or {}).values() for a, b in stints(p))


def side_subs_known(lineup: dict) -> bool:
    """Whether a side's lineup records anyone coming on, so that an empty ``on`` means they stayed on the bench."""
    return any(a > 0 for p in lineup.values() for a, _ in stints(p))


def points(event: dict) -> int:
    """What an event was worth: a penalty try is 7, or 5 and a separate conversion before July 2017."""
    return event.get("value") or POINTS.get(event["type"].lower(), 0)


def events_reconcile(match: dict) -> bool:
    for side in ("home", "away"):
        scores = match[side].get("scores")
        if not scores or sum(points(e) for e in scores) != match[side]["score"]:
            return False
    return True


def blank(team) -> bool:
    return not team or bool(re.fullmatch(r"\d+px", str(team)))


def unattributed_conversions(scores: list, lineup: dict) -> bool:
    """Whether a side's conversions merely repeat the try scorers' names rather than naming the kicker.

    Some sources write "try, converted" against the scorer, which arrives here as a conversion by that player at the
    same minute or the one after.  A kicker converting their own try looks the same, so a side is only rejected if
    every conversion fits the pattern and either several players "kicked" or one of them is a forward.
    """
    kicks = [e for e in scores if e["type"].lower() in ("conversion", "missed conversion") and e.get("player")]
    if not kicks:
        return False
    tries = {(e.get("player"), e.get("minute") or 0) for e in scores if e["type"].lower() == "try"}
    if not all(any((e["player"], (e.get("minute") or 0) - d) in tries for d in (0, 1)) for e in kicks):
        return False
    resolve = resolver(lineup)
    names = {resolve(e["player"]) for e in kicks}
    return len(names) > 1 or any(int(j) <= 8 and p["name"] in names for j, p in lineup.items())


def load_matches(data_dir: str):
    for path in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        name = os.path.basename(path)
        comp = re.sub(r"-\d{4}(-\d{4})?\.json$", "", name)
        data = json.load(open(path, encoding="utf-8"))
        for m in data.get("matches", []) if isinstance(data, dict) else data:
            if m.get("status") == "void" or not m.get("date"):
                continue
            if m["home"].get("score") is None or m["away"].get("score") is None:
                continue
            yield comp, m


def resolver(lineup: dict):
    """Map a scorer's name (full, or a surname unique within the lineup) to the lineup name."""
    full = {p["name"] for p in lineup.values()}
    by_surname = collections.defaultdict(set)
    for n in full:
        parts = n.split()
        for k in range(1, len(parts)):
            by_surname[" ".join(parts[k:])].add(n)
    alias = {s: next(iter(v)) for s, v in by_surname.items() if len(v) == 1 and s not in full}
    return lambda who: who if who in full else alias.get(who)


def build(data_dir: str):
    careers = collections.defaultdict(list)  # name -> rows
    for comp, m in load_matches(data_dir):
        intl = bool(INTERNATIONAL.search(comp))
        ev = events_reconcile(m)
        for side, other in (("home", "away"), ("away", "home")):
            team, lineup = m[side], m[side].get("lineup") or {}
            if not lineup:
                continue
            resolve = resolver(lineup)
            known = side_subs_known(lineup)
            scorers = {resolve(e.get("player") or "") for e in team.get("scores") or []}
            counts = collections.defaultdict(collections.Counter)
            if ev:
                skip = {"penalty try"}
                if unattributed_conversions(team["scores"], lineup):
                    skip |= {"conversion", "missed conversion"}
                for e in team["scores"]:
                    who = resolve(e.get("player") or "")
                    if who and e["type"].lower() not in skip:
                        counts[who][e["type"].lower()] += 1
            for jersey, p in lineup.items():
                minutes = sum(b - a for a, b in stints(p))
                c = counts[p["name"]]
                # A starter, someone with minutes, or someone who scored or was carded certainly played.
                played = bool(minutes > 0 or int(jersey) <= 15 or p["name"] in scorers
                              or p.get("yellows") or p.get("reds"))
                if not played and known:
                    continue
                careers[p["name"]].append([
                    m["date"][:10], team["team"], m[other]["team"], int(side == "home"), int(intl or is_second_side(team["team"])), int(jersey), minutes,
                    int(ev), c["try"], c["conversion"], c["missed conversion"], c["penalty"], c["missed penalty"],
                    c["drop goal"], len(p.get("yellows") or []), len(p.get("reds") or []),
                    team["score"], m[other]["score"], int(played),
                ])
    return careers


def tidy(rows: list[list]) -> list[list]:
    """Name national sides that the source left blank after the player's other caps, and drop what cannot be named."""
    nations = collections.Counter(r[1] for r in rows if r[4] and not blank(r[1]) and is_national_side(r[1]))
    home_nation = nations.most_common(1)[0][0] if nations else None
    out = []
    for r in rows:
        if blank(r[1]):
            if r[4] and home_nation:
                r[1] = home_nation
            else:
                continue
        if blank(r[2]):
            r[2] = "?"
        out.append(r)
    return sorted(out, key=lambda r: r[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../Rugby-Data/json")
    ap.add_argument("--out-dir", default="../blog/assets/data")
    args = ap.parse_args()
    out = os.path.join(args.out_dir, "players")
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.json")):
        os.remove(f)

    index, slugs = [], {}
    for name, rows in sorted(build(args.data_dir).items()):
        rows = tidy(rows)
        total = sum(r[6] for r in rows)
        apps = [r for r in rows if r[-1]]
        if total < MIN_MINUTES:
            continue
        slug = slugify(name)
        if slug in slugs:  # two players with the same ascii name: number the later one
            slugs[slug] += 1
            slug = f"{slug}-{slugs[slug]}"
        else:
            slugs[slug] = 1
        clubs = collections.Counter(r[1] for r in rows if not r[4])
        nation = collections.Counter(r[1] for r in rows if r[4] and is_national_side(r[1]))
        starts = collections.Counter(r[5] for r in rows if r[5] <= 15)
        jersey = starts.most_common(1)[0][0] if starts else None
        teams = sorted({r[1] for r in rows} | {r[2] for r in rows})
        tix = {t: i for i, t in enumerate(teams)}
        compact = [[r[0], tix[r[1]], tix[r[2]]] + r[3:] for r in rows]
        with open(os.path.join(out, f"{slug}.json"), "w", encoding="utf-8") as fh:
            json.dump({"name": name, "teams": teams, "fields": FIELDS, "m": compact}, fh, separators=(",", ":"), ensure_ascii=False)
        index.append({
            "n": name, "s": slug, "c": [t for t, _ in clubs.most_common(3)],
            "i": nation.most_common(1)[0][0] if nation else None,
            "p": GROUPS.get(jersey), "y": [season(apps[0][0]), season(apps[-1][0])], "a": len(apps), "m": total,
        })
    with open(os.path.join(args.out_dir, "players-index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, separators=(",", ":"), ensure_ascii=False)
    by_name = {r["n"]: r["s"] for r in index}
    featured = [by_name[n] for n in FEATURED if n in by_name]
    with open(os.path.join(args.out_dir, "players-featured.json"), "w", encoding="utf-8") as fh:
        json.dump(featured, fh)
    missing = [n for n in FEATURED if n not in by_name]
    print(f"{len(index)} players; featured {len(featured)}" + (f"; not found: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
