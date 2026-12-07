"""The official Leek Wars API, to replay our fights on the site: test leeks, scenarios, fights.

    python -m leekrl.leekwars_api replay --fight output/<id>   a fight of peek --viewer, on the site
    python -m leekrl.leekwars_api replay --checkpoint runs/x.pt --seed 3   a network's fight
    python -m leekrl.leekwars_api replay --player rollout --seed 3         a classic AI's fight
    python -m leekrl.leekwars_api cleanup [--all]          delete the test leeks and scenarios
    python -m leekrl.leekwars_api leek --seed 3            a test leek from a drawn build

A replay plays each recorded action again with a generated LeekScript AI (rl-replay), in one
reused scenario (rl-replay) of two reused test leeks (rl-replay-1, rl-replay-2) that take the
fight's leeks and generator seed; it prints the site's fight and where the two logs part, if
they do.

Needs a session token in the file `token` at the root of the project (ignored by git): it is
sent as the Authorization header of each request, and never printed. Requests go one at a
time, with nothing about who asks but the token.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from .builds import describe, drawn_builds
from .native import ROOT

API = "https://leekwars.com/api/"
PAUSE = 0.3                     # seconds after each request
CHARACTERISTICS = ("life", "strength", "wisdom", "agility", "resistance", "science", "magic",
                   "frequency", "tp", "mp", "cores", "ram")


class ApiError(RuntimeError):
    pass


def _token():
    path = ROOT / "token"
    if not path.is_file():
        raise ApiError(f"no token: put a Leek Wars session token in {path}")
    return path.read_text("utf-8").strip()


def call(method, path, data=None):
    """A request to the API, data sent as JSON. Returns the answer, decoded."""
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(API + path, data=body, method=method, headers={
        "Authorization": "Bearer " + _token(),
        "Content-Type": "application/json; charset=UTF-8",
        "User-Agent": "leekrl-test-fights"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)
        except ValueError:
            detail = error.reason
        raise ApiError(f"{method} {path}: {error.code} {detail}") from None
    finally:
        time.sleep(PAUSE)
    return answer


def item_ids(data=ROOT):
    """Item ids of weapons and chips, by name, as the site knows them."""
    def read(name):
        with open(Path(data) / name, encoding="utf-8-sig") as file:
            return json.load(file).values()
    return ({w["name"]: w["item"] for w in read("weapons.json")},
            {c["name"]: c["id"] for c in read("chips.json")})


def test_leek_data(build, name):
    """What the site's test leek of a build holds: final characteristics (components and
    alterations included: test leeks have none), weapons and chips by item id."""
    d = describe(build)
    weapons, chips = item_ids()
    data = {"name": name, "level": 301}
    data.update({c: int(d["stats"][c]) for c in CHARACTERISTICS})
    data["weapons"] = [weapons[w] for w in d["weapons"]]
    data["chips"] = [chips[c] for c in d["chips"]]
    return data


def new_test_leek(name, data):
    """Creates a test leek and gives it data. Returns its id."""
    created = call("POST", "test-leek/new", {"name": name})
    call("POST", "test-leek/update", {"id": created["id"], "data": json.dumps(data)})
    return created["id"]


LEEKSCRIPT_VERSION = 4
SOLO = 0


def ai_path(name, code):
    """The path of an AI of the farmer's root folder holding this code: created if needed,
    rewritten otherwise."""
    tree = call("GET", "ai/get-farmer-tree")
    # Files have a path, no name: at the root, the path is the name.
    found = [ai for ai in tree.get("files", []) if ai.get("path") == name]
    if found:
        path = found[0]["path"]
    else:
        path = call("POST", "ai/create", {"folder": "", "version": LEEKSCRIPT_VERSION,
                                          "name": name, "starter": False})["path"]
    call("POST", "ai/write", {"path": path, "code": code})
    return path


def new_scenario(name, data, team1, team2):
    """A test scenario: its data (type, seed, map...) and leeks, (leek id, AI path) per team.
    Returns its id."""
    scenario = call("POST", "test-scenario/new", {"name": name})["id"]
    call("POST", "test-scenario/update", {"id": scenario, "data": json.dumps(data)})
    for team, leeks in enumerate((team1, team2)):
        for leek, ai in leeks:
            call("POST", "test-scenario/add-leek", {"scenario_id": scenario, "leek": leek,
                                                     "team": team, "ai": ai})
    return scenario


REPLAY = "rl-replay"    # the AI and scenario of replays; their test leeks: rl-replay-1 and -2


def replay_scenario(seed, ai, leeks):
    """The scenario that replays our fights, reused: its two test leeks take the data of the
    fight's leeks (team 1, then team 2), and it takes the fight's generator seed. Returns its
    id."""
    state = call("GET", "test-scenario/get-all")
    ids = []
    for team, data in enumerate(leeks, 1):
        name = f"{REPLAY}-{team}"
        data = {**data, "name": name}
        found = [leek["id"] for leek in state.get("leeks", []) if leek.get("name") == name]
        if found:
            call("POST", "test-leek/update", {"id": found[0], "data": json.dumps(data)})
            ids.append(found[0])
        else:
            ids.append(new_test_leek(name, data))
    settings = {"type": SOLO, "seed": seed, "ai": ai}
    wanted = [[(ids[0], ai)], [(ids[1], ai)]]
    for scenario in state.get("scenarios", {}).values():
        teams = [[(entry.get("id"), entry.get("ai")) for entry in scenario.get(f"team{team}", [])]
                 for team in (1, 2)]
        if scenario.get("name") == REPLAY and teams == wanted:
            call("POST", "test-scenario/update", {"id": scenario["id"],
                                                  "data": json.dumps(settings)})
            return scenario["id"]
    return new_scenario(REPLAY, settings, *wanted)


def cleanup(everything=False):
    """Deletes what our commands left on the account: test leeks and scenarios named rl-...,
    except those replays reuse; with everything, those and our AIs too. Nothing else.
    Returns what was deleted, by kind."""
    state = call("GET", "test-scenario/get-all")
    kept = set() if everything else {REPLAY, f"{REPLAY}-1", f"{REPLAY}-2"}

    def ours(name):
        return isinstance(name, str) and name.startswith("rl-") and name not in kept
    deleted = {"scenarios": [], "test leeks": [], "AIs": []}
    for scenario in state.get("scenarios", {}).values():
        if ours(scenario.get("name")):
            call("DELETE", "test-scenario/delete", {"id": scenario["id"]})
            deleted["scenarios"].append(scenario["name"])
    for leek in state.get("leeks", []):
        if ours(leek.get("name")):
            call("DELETE", "test-leek/delete", {"id": leek["id"]})
            deleted["test leeks"].append(leek["name"])
    if everything:
        for ai in call("GET", "ai/get-farmer-tree").get("files", []):
            if ai.get("path") in ("rl-idle", REPLAY):
                call("DELETE", "ai/delete", {"path": ai["path"]})
                deleted["AIs"].append(ai["path"])
    return deleted


def run_scenario(scenario, ai, timeout=120):
    """Runs a test scenario, and waits for its fight: the fight, as fight/get gives it."""
    fight_id = call("POST", "ai/test-scenario", {"scenario_id": scenario, "ai_id": ai})["fight"]
    waited = 0.0
    while True:
        answer = call("GET", f"fight/get/{fight_id}")
        fight = answer.get("fight", answer)
        if fight.get("status") == 2 or waited > timeout:
            return fight
        time.sleep(1)
        waited += 1 + PAUSE


def fight_summary(fight):
    """What decides a fight's setup: seed, map, starting cells; and its actions."""
    data = fight.get("data") or {}
    return {"id": fight.get("id"), "status": fight.get("status"), "seed": fight.get("seed"),
            "winner": fight.get("winner"),
            "map": json.dumps((data.get("map") or {}), sort_keys=True),
            "cells": [(leek.get("name"), leek.get("cellPos")) for leek in data.get("leeks", [])],
            "actions": json.dumps(data.get("actions"))}


def report_leek_data(leek):
    """A test leek holding a leek of one of our fight reports: its characteristics at the start
    and its equipment."""
    data = {"name": leek["name"], "level": leek.get("level", 301)}
    data.update({c: int(leek[c]) for c in CHARACTERISTICS})
    data["weapons"] = list(leek["equipment"]["weapons"])
    data["chips"] = list(leek["equipment"]["chips"])
    return data


def local_fight(seed, known_probability=0.1, player="greedy"):
    """A fight of our environment, a classic AI playing both sides: its report and its
    generator seed."""
    import numpy as np

    from .builds import load_known_builds
    from .vec import VecEnv
    with VecEnv(1, threads=1, seed=seed, known_builds=load_known_builds(),
                known_probability=known_probability) as env:
        env.record(0)
        env.reset()
        while not env.done[0]:
            env.step(env.scripted(player, np.array([0])))
        return env.report(0), env.report_seed(0)


def network_fight(checkpoint, seed, known_probability=0.1, opponent="self", greedy=False):
    """A fight of a network, as peek records it: its report and its generator seed."""
    from .builds import load_known_builds
    from .peek import record
    from .train import load_policy, world
    model, data = load_policy(checkpoint)
    settings = world(data["config"])
    settings["known_probability"] = known_probability
    fight = record(model, 1, seed, load_known_builds(), opponent, report=True, greedy=greedy,
                   **settings)[0]
    if fight["report"] is None:
        raise ApiError(f"the fight of seed {seed} did not end")
    return fight["report"], fight["generator_seed"]


def saved_fight(path):
    """A fight of the fight viewer's output (its folder, or its fight.json): its report and
    its seed, the generator's since peek keeps it."""
    path = Path(path)
    if path.is_dir():
        path = path / "fight.json"
    with open(path, encoding="utf-8") as file:
        document = json.load(file)
    return document["data"], document["seed"]


START_TURN, END_TURN, NEW_TURN, SUMMON, MOVE, USE_CHIP, SET_WEAPON, USE_WEAPON = (
    7, 8, 6, 9, 10, 12, 13, 16)


def replay_plan(report, data=ROOT):
    """What each entity did, turn by turn, from one of our fight reports, in LeekScript's
    terms: {entity: {turn: [step]}}, each step [kind, ...]: 1 move along cells, 2 take a weapon
    (item id), 3 use the weapon on a cell, 4 use a chip (id) on a cell, 5 summon with a chip on
    a cell."""
    def read(name):
        with open(Path(data) / name, encoding="utf-8-sig") as file:
            return json.load(file).values()
    weapon_item = {w["template"]: w["item"] for w in read("weapons.json")}
    chip_id = {c["template"]: c["id"] for c in read("chips.json")}
    plan, turn, actor = {}, 1, None
    actions = report["actions"]
    for i, action in enumerate(actions):
        kind = action[0]
        if kind == NEW_TURN:
            turn = action[1]
        elif kind == START_TURN:
            actor = action[1]
            plan.setdefault(actor, {}).setdefault(turn, [])
        elif kind == END_TURN:
            actor = None
        elif actor is None:
            continue
        elif kind == MOVE and action[1] == actor:
            plan[actor][turn].append([1, list(action[3])])
        elif kind == SET_WEAPON:
            plan[actor][turn].append([2, weapon_item[action[1]]])
        elif kind == USE_WEAPON:
            plan[actor][turn].append([3, action[1]])
        elif kind == USE_CHIP:
            summons = i + 1 < len(actions) and actions[i + 1][0] == SUMMON
            plan[actor][turn].append([5 if summons else 4, chip_id[action[1]], action[2]])
    return plan


CHUNK = 30000   # characters of plan per string: Java's constants hold 65535 bytes at most


def plan_chunks(plan):
    """A plan as text, in strings of whole segments "|entity,turn=step;step|", each step its
    numbers joined by commas (a move: 1 then its cells)."""
    chunks, current = [], ""
    for entity, turns in plan.items():
        for turn, steps in turns.items():
            if not steps:
                continue
            text = ";".join(",".join(str(n) for n in ([step[0], *step[1]] if step[0] == 1
                                                      else step)) for step in steps)
            segment = f"|{entity},{turn}={text}"
            if current and len(current) + len(segment) + 1 > CHUNK:
                chunks.append(current + "|")
                current = ""
            current += segment
    if current:
        chunks.append(current + "|")
    return chunks


def replay_ai(plan):
    """A LeekScript AI that plays a plan for every entity: leeks, and the summons they create
    (which run the same function on their turns). The plan is text: LeekScript compiles to Java,
    where a literal map of a long fight is a method beyond the JVM's 64 KB (CODE_TOO_LARGE),
    and strings are constants."""
    chunks = ", ".join(f'"{chunk}"' for chunk in plan_chunks(plan))
    return f"""// Generated by leekrl: replays a fight of leekwars-reinforcement-learning.
global PLAN = [{chunks}];

function steps() {{
	var key = "|" + getEntity() + "," + getTurn() + "=";
	for (var chunk in PLAN) {{
		var at = indexOf(chunk, key);
		if (at >= 0) {{
			var start = at + length(key);
			return split(substring(chunk, start, indexOf(chunk, "|", start) - start), ";");
		}}
	}}
	return [];
}}

function play() {{
	for (var step in steps()) {{
		var f = split(step, ",");
		var kind = number(f[0]);
		if (kind == 1) {{
			for (var i = 1; i < count(f); i++) moveTowardCell(number(f[i]), 1);
		}} else if (kind == 2) {{
			setWeapon(number(f[1]));
		}} else if (kind == 3) {{
			useWeaponOnCell(number(f[1]));
		}} else if (kind == 4) {{
			useChipOnCell(number(f[1]), number(f[2]));
		}} else if (kind == 5) {{
			summon(number(f[1]), number(f[2]), play);
		}}
	}}
}}

play();
"""


def _merged_moves(actions):
    """Actions, consecutive moves of an entity merged into one: the replay moves cell by cell."""
    merged = []
    for action in actions:
        if (action[0] == MOVE and merged and merged[-1][0] == MOVE and
                merged[-1][1] == action[1]):
            merged[-1] = [MOVE, action[1], action[2], list(merged[-1][3]) + list(action[3])]
        else:
            merged.append(list(action))
    return merged


def first_difference(ours, theirs):
    """Where two action logs part: (position, our action, theirs), or None if they agree."""
    ours, theirs = _merged_moves(ours), _merged_moves(theirs)
    for i, (a, b) in enumerate(zip(ours, theirs)):
        if a != b:
            return i, a, b
    if len(ours) != len(theirs):
        i = min(len(ours), len(theirs))
        return i, ours[i] if i < len(ours) else None, theirs[i] if i < len(theirs) else None
    return None


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m leekrl.leekwars_api")
    commands = parser.add_subparsers(dest="command", required=True)
    leek = commands.add_parser("leek", help="a test leek from a drawn build")
    leek.add_argument("--seed", type=int, default=1)
    leek.add_argument("--semi-random", action="store_true", help="a semi-random build")
    leek.add_argument("--name")
    seeds = commands.add_parser("seed-test", help="does a test scenario's seed decide its fight?")
    seeds.add_argument("--seed", type=int, default=123456)
    seeds.add_argument("--scenario", type=int, help="an existing one, else a new one")
    setup = commands.add_parser("setup-test", help="the map and starting cells of one of our "
                                                   "fights, against the site's with its seed")
    setup.add_argument("--seed", type=int, default=7, help="of our environment")
    setup.add_argument("--known-probability", type=float, default=0.1)
    replay = commands.add_parser(
        "replay", help="one of our fights replayed on the site, and compared action by action: "
                       "a fight of the viewer's output, of a network, or of a classic AI")
    source = replay.add_mutually_exclusive_group()
    source.add_argument("--fight", metavar="PATH",
                        help="a fight of the viewer's output (folder or fight.json), as peek "
                             "--viewer writes them")
    source.add_argument("--checkpoint", help="a network plays the fight, as in peek")
    source.add_argument("--player", default="greedy",
                        help="the classic AI that plays both sides otherwise")
    replay.add_argument("--seed", type=int, default=7, help="of our environment")
    replay.add_argument("--known-probability", type=float, default=0.1)
    replay.add_argument("--opponent", choices=("self", "random", "idle"), default="self",
                        help="with --checkpoint, as in peek")
    replay.add_argument("--greedy", action="store_true",
                        help="with --checkpoint, the network takes its likeliest action")
    clean = commands.add_parser("cleanup", help="delete the rl- test leeks and scenarios, "
                                                "except those replays reuse")
    clean.add_argument("--all", action="store_true",
                       help="those too, and the AIs rl-idle and rl-replay")
    options = parser.parse_args(arguments)
    if options.command == "cleanup":
        for kind, names in cleanup(options.all).items():
            print(f"{kind}: {len(names)} deleted" + (f" ({', '.join(names)})" if names else ""))
        return
    if options.command == "replay":
        if options.fight:
            report, seed = saved_fight(options.fight)
            origin = f"fight {options.fight}"
        elif options.checkpoint:
            report, seed = network_fight(options.checkpoint, options.seed,
                                         options.known_probability, options.opponent,
                                         options.greedy)
            origin = f"{options.checkpoint}, environment seed {options.seed}"
        else:
            report, seed = local_fight(options.seed, options.known_probability, options.player)
            origin = f"{options.player}, environment seed {options.seed}"
        ai = ai_path(REPLAY, replay_ai(replay_plan(report)))
        leeks = sorted((leek for leek in report["leeks"] if not leek.get("summon")),
                       key=lambda leek: leek["team"])
        scenario = replay_scenario(seed, ai, [report_leek_data(leek) for leek in leeks])
        site = run_scenario(scenario, ai)
        theirs = (site.get("data") or {}).get("actions") or []
        ours = report["actions"]
        print(f"our fight ({origin}): generator seed {seed}, {len(ours)} actions; site: "
              f"{len(theirs)} actions, winner {site.get('winner')}")
        print(f"  https://leekwars.com/fight/{site.get('id')}")
        difference = first_difference(ours, theirs)
        if difference is None:
            print("  IDENTICAL: every action, damage and effect is the same")
        else:
            i, a, b = difference
            print(f"  first difference at action {i}: ours {a}, site {b}")
            context = _merged_moves(ours)[max(0, i - 4):i]
            print(f"  before it (ours): {context}")
            cells = [[leek.get("cellPos") for leek in fight.get("leeks", [])
                      if not leek.get("summon")] for fight in (report, site.get("data") or {})]
            if cells[0] != cells[1]:
                print(f"  the leeks start elsewhere (ours {cells[0]}, site {cells[1]}): the "
                      f"seed is not the generator's (a fight.json written before peek kept "
                      f"it?)")
        return
    if options.command == "setup-test":
        report, seed = local_fight(options.seed, options.known_probability)
        leeks = [leek for leek in report["leeks"] if not leek.get("summon")]
        idle = ai_path("rl-idle", "// Ends its turns: nothing else.\n")
        ids = {}
        for leek in leeks:
            name = f"rl-{options.seed}-team{leek['team']}"
            ids[leek["team"]] = new_test_leek(name, report_leek_data({**leek, "name": name}))
        teams = sorted(ids)
        scenario = new_scenario(f"rl-setup-{options.seed}", {"type": SOLO, "seed": seed,
                                                              "ai": idle},
                                [(ids[teams[0]], idle)], [(ids[teams[1]], idle)])
        site = run_scenario(scenario, idle)
        ours_map = report["map"]
        theirs_map = (site.get("data") or {}).get("map") or {}
        ours_cells = [(leek["team"], leek["cellPos"]) for leek in leeks]
        theirs_cells = [(leek.get("team"), leek.get("cellPos"))
                        for leek in (site.get("data") or {}).get("leeks", [])
                        if not leek.get("summon")]
        print(f"our fight: environment seed {options.seed}, generator seed {seed}; "
              f"site: scenario {scenario}, fight {site.get('id')}, seed {site.get('seed')}")
        print(f"  obstacles: ours {len(ours_map.get('obstacles', {}))}, site "
              f"{len(theirs_map.get('obstacles', {}))}: "
              f"{'same' if ours_map.get('obstacles') == theirs_map.get('obstacles') else 'DIFFERENT'}")
        print(f"  map type: ours {ours_map.get('type')}, site {theirs_map.get('type')}")
        print(f"  starting cells (team, cell): ours {ours_cells}, site {theirs_cells}")
        return
    if options.command == "seed-test":
        idle = ai_path("rl-idle", "// Ends its turns: nothing else.\n")
        scenario = options.scenario
        if scenario is None:
            leeks = []
            for build_seed in (3, 4):
                source, build = drawn_builds(1, build_seed, semi_random=0)[0]
                name = f"rl-{source}-{build_seed}"
                leeks.append(new_test_leek(name, test_leek_data(build, name)))
            scenario = new_scenario("rl-seed-test", {"type": SOLO, "seed": options.seed,
                                                     "ai": idle},
                                    [(leeks[0], idle)], [(leeks[1], idle)])
            print(f"test leeks {leeks}")
        print(f"AI {idle}, scenario {scenario}, seed {options.seed}")
        runs = [fight_summary(run_scenario(scenario, idle)) for _ in range(2)]
        for run in runs:
            print(f"fight {run['id']}: status {run['status']}, seed {run['seed']}, winner "
                  f"{run['winner']}, cells {run['cells']}, {len(json.loads(run['actions']) or [])} "
                  f"actions")
        for key in ("seed", "map", "cells", "actions"):
            print(f"  {key}: {'same' if runs[0][key] == runs[1][key] else 'DIFFERENT'}")
        return
    if options.command == "leek":
        source, build = drawn_builds(1, options.seed,
                                     semi_random=1 if options.semi_random else 0)[0]
        name = options.name or f"rl-{source}-{options.seed}"
        data = test_leek_data(build, name)
        print("sending:", json.dumps(data))
        leek_id = new_test_leek(name, data)
        stored = [entry for entry in call("GET", "test-scenario/get-all").get("leeks", [])
                  if entry.get("id") == leek_id]
        print(f"test leek {leek_id} created; the site holds:",
              json.dumps(stored[0] if stored else None))


if __name__ == "__main__":
    main()
