"""The builds of the best leeks, from their last 1v1 fight, as known builds.

    python -m leekrl.top_builds --count 100

Reads the ranking of active leeks by talent from the Leek Wars API, then for each leek its
most recent finished solo fight (from its fight history), and in that fight's report the
leek's own loadout: characteristics at the start of the fight, components with their
alterations, weapons and chips. Builds that the environment refuses (an item outside the
action space, for instance) are left out and listed. Overwrites builds/known_builds.json,
by design: hand-written builds belong in builds/unusual_builds.json.

Only public pages are asked for, a request at a time, with nothing about who asks.
"""

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from .builds import _read, load_known_builds
from .native import ROOT, STATS

API = "https://leekwars.com/api/"
SOLO, FINISHED, TEST = 0, 2, 0
PAUSE = 0.3                     # seconds between requests


def get(path):
    request = urllib.request.Request(API + path, headers={"User-Agent": "leekrl-build-import"})
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.load(response)
    time.sleep(PAUSE)
    return result


def top_leeks(count):
    """The best active leeks by talent: dictionaries with id, name, rank, talent."""
    leeks, page = [], 1
    while len(leeks) < count:
        ranking = get(f"ranking/get-active/leek/talent/{page}/null")["ranking"]
        if not ranking:
            break
        leeks += ranking
        page += 1
    return leeks[:count]


def last_solo_fight(leek_id):
    """The most recent finished solo fight of a leek, from its history, or None."""
    fights = [f for f in get(f"history/get-leek-history/{leek_id}")["fights"]
              if f["type"] == SOLO and f["status"] == FINISHED and f["context"] != TEST]
    return max(fights, key=lambda f: f["date"]) if fights else None


def loadout_entry(fight, leek, data=ROOT):
    """A known build from a leek's equipment in a fight's report."""
    by_item = {w["item"]: w["name"] for w in _read(Path(data) / "weapons.json").values()}
    by_chip = {c["id"]: c["name"] for c in _read(Path(data) / "chips.json").values()}
    by_template = {c["template"]: c["name"] for c in _read(Path(data) / "components.json").values()}
    entries = [e for e in fight["data"]["leeks"] if not e.get("summon")]
    mine = [e for e in entries if e["name"] == leek["name"]]
    if len(entries) != 2 or len(mine) != 1:
        raise ValueError("not a 1v1 fight with this leek")
    entry = mine[0]
    equipment = entry["equipment"]
    unknown = ([f"weapon {i}" for i in equipment["weapons"] if i not in by_item] +
               [f"chip {i}" for i in equipment["chips"] if i not in by_chip] +
               [f"component {c['template']}" for c in equipment["components"]
                if c["template"] not in by_template])
    if unknown:
        raise ValueError(f"unknown items: {', '.join(unknown)}")
    components = []
    for c in equipment["components"]:
        altered = {k: v for k, v in (c.get("stats") or {}).items() if v}
        name = by_template[c["template"]]
        components.append({"name": name, "stats": altered} if altered else name)
    return {"name": leek["name"], "weight": 1.0, "leek": leek["id"], "rank": leek["rank"],
            "talent": leek["talent"], "fight": fight["id"],
            "loadout": equipment.get("loadout"),
            "characteristics": {s: entry[s] for s in STATS},
            "components": components,
            "weapons": [by_item[i] for i in equipment["weapons"]],
            "chips": [by_chip[i] for i in equipment["chips"]]}


def legal(entry):
    """None if the environment accepts the build, else why not."""
    from .vec import VecEnv
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "build.json"
        path.write_text(json.dumps({"builds": [entry]}), "utf-8")
        try:
            VecEnv(1, threads=1, known_builds=load_known_builds(path)).close()
        except ValueError as error:
            return str(error)
    return None


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m leekrl.top_builds")
    parser.add_argument("--count", type=int, default=100, help="how many of the best leeks")
    parser.add_argument("--out", default=str(ROOT / "builds" / "known_builds.json"))
    options = parser.parse_args(arguments)
    builds, skipped = [], []
    names = set()
    for leek in top_leeks(options.count):
        label = f"#{leek['rank']} {leek['name']} ({leek['id']})"
        try:
            fight = last_solo_fight(leek["id"])
            if fight is None:
                skipped.append((label, "no finished 1v1 fight in its history"))
                continue
            entry = loadout_entry(get(f"fight/get/{fight['id']}"), leek)
        except (ValueError, OSError, KeyError) as error:
            skipped.append((label, str(error)))
            continue
        refused = legal(entry)
        if refused:
            skipped.append((label, refused))
            continue
        if entry["name"] in names:
            entry["name"] = f"{entry['name']} ({leek['id']})"
        names.add(entry["name"])
        builds.append(entry)
        print(f"{label}: fight {entry['fight']}, loadout {entry['loadout']!r}", flush=True)
    path = Path(options.out)
    path.write_text(json.dumps({"builds": builds}, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"\n{len(builds)} builds written to {path}; {len(skipped)} left out:")
    for label, why in skipped:
        print(f"  {label}: {why}")
    if not builds:
        sys.exit("error: no build")


if __name__ == "__main__":
    main()
