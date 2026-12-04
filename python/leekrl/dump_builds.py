"""The builds training fights are played with, written as JSON to look into them.

    python -m leekrl.dump_builds --count 1000 --out runs/builds.json

Each pick is drawn as a side of a training fight is: a known build with the probability of
training (by weight among them), else a semi-random build as often as in training, else a
random build, from the same generators and settings. The same distribution as training, not
the very builds of a run.

The file holds:
  meta        settings, the game data's hash, the order of characteristics
  bars        what the least coherent known build reaches on each measure (see below)
  items       every weapon and chip of the action space: properties and effects, by name
  components  every component: id and characteristics, by name
  known       the known builds, described like the picks
  builds      the picks

Each build: source ("random", "semi-random" or "known"), name for known ones, final characteristics,
points bought and capital spent on each, components (each with its alteration: what it
adds to or removes from characteristics, {} if not altered; drawn builds have none), weapons,
chips, RAM, legendary weapons, damaging items by the characteristic they scale with
(direct damage: strength, poison and superinfection: magic, nova damage: science), the
effective attack (the characteristic its damaging items scale with, on average), the best
damage of a turn before shields and critical hits (see show_builds.best_turn), and whether
it reaches each bar.
"""

import argparse
import ctypes
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .builds import describe, drawn_builds, load_known_builds
from .native import ROOT, STATS, library
from .show_builds import attacks, best_turn

EFFECT_NAMES = {
    1: "damage", 2: "heal", 3: "buff strength", 4: "buff agility", 5: "relative shield",
    6: "absolute shield", 7: "buff MP", 8: "buff TP", 9: "debuff", 10: "teleport",
    11: "permutation", 12: "vitality", 13: "poison", 14: "summon", 15: "resurrect",
    16: "kill", 17: "shackle MP", 18: "shackle TP", 19: "shackle strength",
    20: "damage return", 21: "buff resistance", 22: "buff wisdom", 23: "antidote",
    24: "shackle magic", 25: "aftereffect", 26: "vulnerability",
    27: "absolute vulnerability", 28: "life damage", 29: "steal absolute shield",
    30: "nova damage", 31: "raw buff MP", 32: "raw buff TP", 37: "raw absolute shield",
    38: "raw buff strength", 39: "raw buff magic", 40: "raw buff science",
    41: "raw buff agility", 42: "raw buff resistance", 43: "propagation",
    44: "raw buff wisdom", 45: "nova vitality", 46: "attract", 47: "shackle agility",
    48: "shackle wisdom", 49: "remove shackles", 51: "push", 52: "raw buff power",
    53: "repel", 54: "raw relative shield", 57: "raw heal", 59: "add state",
    60: "total debuff", 61: "steal life", 62: "multiply stats",
    63: "damage to resistance", 64: "superinfection", 65: "raw shackle strength"}
# What a damaging effect scales with.
SCALES = {1: "strength", 13: "magic", 64: "magic", 30: "science"}
MEASURES = ("effective_attack", "tp", "mp", "life")


def _read(name, data):
    with open(Path(data) / name, encoding="utf-8-sig") as file:
        return list(json.load(file).values())


def item_table(data=ROOT):
    """Weapons and chips by name, as the game data describes them."""
    from .items import item_ids
    weapons, chips = item_ids()
    in_space = {int(i) for i in weapons}, {int(i) for i in chips}
    result = {}
    for kind, file, key, ids in (("weapon", "weapons.json", "item", in_space[0]),
                                 ("chip", "chips.json", "id", in_space[1])):
        for item in _read(file, data):
            if item[key] not in ids:
                continue
            effects = lambda name: [
                {"id": e["id"], "name": EFFECT_NAMES.get(e["id"], str(e["id"])),
                 "min": e["value1"], "max": e["value1"] + e["value2"], "turns": e["turns"],
                 "targets": e["targets"], "modifiers": e["modifiers"]}
                for e in item.get(name, [])]
            result[item["name"]] = {
                "kind": kind, "item": item[key], "cost": item["cost"],
                "min_range": item["min_range"], "max_range": item["max_range"],
                "area": item["area"], "launch_type": item["launch_type"], "los": item["los"],
                "max_uses": item.get("max_uses", -1), "cooldown": item.get("cooldown", 0),
                "legendary": bool(item.get("forgotten", False)),
                "effects": effects("effects"), "passive_effects": effects("passive_effects")}
    return result


def component_table(data=ROOT):
    return {c["name"]: {"id": c["id"], "stats": dict(c["stats"])}
            for c in _read("components.json", data)}


def known_components(known_file=None, data=ROOT):
    """For each known build, its components as the files give them: [{"name", "alteration"}]."""
    from .builds import known_entries
    entries = known_entries(known_file, data)
    return {entry["name"]: [{"name": c, "alteration": {}} if isinstance(c, str) else
                            {"name": c["name"],
                             "alteration": {k: v for k, v in (c.get("stats") or {}).items() if v}}
                            for c in entry["components"]]
            for entry in entries}


def complete(build, items, damage_table, source, name=None, components=None):
    """Everything about a build. components: those of a known build, with their alterations;
    random builds have none."""
    lib = library()
    d = describe(build)
    stats = d["stats"]
    bought = d["bought"]
    capital = {s: lib.leekrl_build_cost(i, bought[s]) for i, s in enumerate(STATS)}
    scaling = []
    for weapon_or_chip in d["weapons"] + d["chips"]:
        effects = [e for e in items[weapon_or_chip]["effects"] if e["id"] in SCALES]
        if effects:
            scaling.append(SCALES[max(effects, key=lambda e: e["min"])["id"]])
    damage, used = best_turn(d, damage_table)
    if components is None:
        components = [{"name": c, "alteration": {}} for c in d["components"]]
    return {
        "source": source, "name": name, "stats": stats, "bought": bought,
        "capital": capital, "capital_spent": sum(capital.values()),
        "components": components,
        "weapons": d["weapons"], "chips": d["chips"], "chip_count": len(d["chips"]),
        "ram": stats["ram"],
        "legendary_weapons": [w for w in d["weapons"] if items[w]["legendary"]],
        "damaging_items": dict(Counter(scaling)),
        "effective_attack": round(float(np.mean([max(stats[s], 0) for s in scaling])), 1)
        if scaling else 0.0,
        "best_turn": {"damage": round(damage), "items": [list(u) for u in used]}}


def dump(count, seed=1, known_probability=0.1, skew=None, known_file=None, semi_random=0.5,
         tilt=None):
    items, damage_table = item_table(), attacks()
    known = load_known_builds(known_file)
    parts = known_components(known_file)
    described_known = [complete(build, items, damage_table, "known", name, parts[name])
                       for name, _, build in known]
    bars = {k: min(b[k] if k == "effective_attack" else b["stats"][k] for b in described_known)
            for k in MEASURES}

    def judged(entry):
        values = {k: entry[k] if k == "effective_attack" else entry["stats"][k]
                  for k in MEASURES}
        reaches = {k: bool(values[k] >= bars[k]) for k in MEASURES}
        reaches["all"] = all(reaches.values())
        return {**entry, "reaches_bars": reaches}

    rng = np.random.default_rng(seed)
    weights = np.array([w for _, w, _ in known], float)
    pool = iter(drawn_builds(count, seed, skew, semi_random, tilt))
    builds = []
    for index in range(count):
        if known and rng.random() < known_probability:
            k = int(rng.choice(len(known), p=weights / weights.sum()))
            entry = complete(known[k][2], items, damage_table, "known", known[k][0],
                             parts[known[k][0]])
        else:
            source, build = next(pool)
            entry = complete(build, items, damage_table, source)
        builds.append(judged({"index": index, **entry}))
    return {
        "meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "count": count, "seed": seed,
                 "known_probability": known_probability, "semi_random": semi_random,
                 "tilt": tilt if tilt is not None else "training's (1.0)",
                 "skew": skew if skew is not None else "training's (2.0)",
                 "stats": list(STATS), "capital": 1780, "level": 301,
                 "data_hash": library().leekrl_item_snapshot_hash().decode(),
                 "note": "Drawn as training draws them: the same distribution, not the very "
                         "builds of a run."},
        "bars": bars, "items": items, "components": component_table(),
        "known": [judged(entry) for entry in described_known], "builds": builds}


def main():
    parser = argparse.ArgumentParser(prog="python -m leekrl.dump_builds")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--known-probability", type=float, default=0.1)
    parser.add_argument("--skew", type=float, help="that of training by default")
    parser.add_argument("--semi-random", type=float, default=0.5,
                        help="share of semi-random builds among the drawn ones")
    parser.add_argument("--tilt", type=float, help="that of training by default")
    parser.add_argument("--out", default=str(ROOT / "runs" / "builds.json"))
    options = parser.parse_args()
    data = dump(options.count, options.seed, options.known_probability, options.skew,
                semi_random=options.semi_random, tilt=options.tilt)
    path = Path(options.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), "utf-8")
    sources = Counter(b["source"] for b in data["builds"])
    print(f"{path}: {dict(sources)}, {sum(b['reaches_bars']['all'] for b in data['builds'])} "
          f"reaching every bar")


if __name__ == "__main__":
    main()
