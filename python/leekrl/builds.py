"""Known builds: by default those of builds/known_builds.json (top leeks' loadouts, see
top_builds.py) and builds/unusual_builds.json (written by hand), together."""

import ctypes
import json
from pathlib import Path

import numpy as np

from .native import ROOT, STATS, Build, BuildOptions, library


def _read(path):
    with open(path, encoding="utf-8-sig") as file:
        return json.load(file)


def _ids(names, known, kind, build):
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"build {build!r}: unknown {kind}: {', '.join(unknown)}")
    return [known[name] for name in names]


# Read together when no file is given, those that exist.
KNOWN_FILES = ("known_builds.json", "unusual_builds.json")


def known_files(path=None, data=ROOT):
    """The files of known builds: path (several separated by commas), or KNOWN_FILES."""
    if path:
        return [Path(p) for p in str(path).split(",") if p]
    return [Path(data) / "builds" / name for name in KNOWN_FILES
            if (Path(data) / "builds" / name).exists()]


def known_entries(path=None, data=ROOT):
    """The entries of the files of known builds, one file after the other."""
    return [entry for file in known_files(path, data) for entry in _read(file)["builds"]]


def load_known_builds(path=None, data=ROOT):
    """List of (name, weight, Build), from the files of known_files. Characteristics in the
    files include components.

    A component is its name, or {"name": ..., "stats": {stat: points}} when altered: stats
    are what the alteration adds, or removes (negative), as the Leek Wars API gives them.
    Only the format is checked here: VecEnv checks that each build is legal. Alterations
    are not checked.
    """
    data = Path(data)
    weapons = {w["name"]: w["item"] for w in _read(data / "weapons.json").values()}
    chips = {c["name"]: c["id"] for c in _read(data / "chips.json").values()}
    components = {c["name"]: c for c in _read(data / "components.json").values()}
    base = [library().leekrl_build_base(i) for i in range(len(STATS))]
    builds, names = [], set()
    for entry in known_entries(path, data):
        name = entry["name"]
        if name in names:
            raise ValueError(f"build {name!r} appears twice")
        names.add(name)
        totals = entry["characteristics"]
        altered = dict.fromkeys(STATS, 0)
        parts = []
        for component in entry["components"]:
            if isinstance(component, str):
                component = {"name": component}
            unknown = set(component.get("stats") or {}) - set(STATS)
            if unknown:
                raise ValueError(f"build {name!r}: unknown altered stats: "
                                 f"{', '.join(sorted(unknown))}")
            for stat, points in (component.get("stats") or {}).items():
                altered[stat] += points
            parts.append(component["name"])
        if set(totals) != set(STATS):
            wrong = ", ".join(sorted(set(totals) ^ set(STATS)))
            raise ValueError(f"build {name!r}: missing or unknown characteristics: {wrong}")
        ids = _ids(parts, {n: c["id"] for n, c in components.items()}, "components", name)
        for key, values, count in (("components", parts, 8),
                                   ("weapons", entry["weapons"], 4)):
            if len(values) != count:
                raise ValueError(f"build {name!r}: {count} {key} expected, not {len(values)}")
        if len(entry["chips"]) > 32:
            raise ValueError(f"build {name!r}: more than 32 chips")
        build = Build()
        build.components[:] = ids
        build.weapons[:] = _ids(entry["weapons"], weapons, "weapons", name)
        for i, chip in enumerate(_ids(entry["chips"], chips, "chips", name)):
            build.chips[i] = chip
        build.n_chips = len(entry["chips"])
        for i, stat in enumerate(STATS):
            given = sum(dict(components[c]["stats"]).get(stat, 0) for c in parts)
            build.altered[i] = altered[stat]
            build.bought[i] = totals[stat] - base[i] - given - altered[stat]
        builds.append((name, float(entry.get("weight", 1)), build))
    return builds


def random_builds(count, seed=1, skew=None):
    """Random builds, as training fights draw them (without semi-random ones)."""
    return [build for _, build in drawn_builds(count, seed, skew, semi_random=0)]


def drawn_builds(count, seed=1, skew=None, semi_random=0.5, tilt=None):
    """Builds drawn as for training fights where known builds are not used, each with how:
    ("random" or "semi-random", build). semi_random: the share of semi-random ones."""
    lib = library()
    rng = np.random.default_rng(seed)
    excluded = ctypes.POINTER(ctypes.c_int)(ctypes.c_int.in_dll(lib,
                                                               "leekrl_solo_excluded_items"))
    size = ctypes.c_size_t.in_dll(lib, "leekrl_solo_excluded_count")
    catalog, pool = ctypes.c_void_p(), None
    options, state, builds = BuildOptions(), ctypes.c_uint64(seed), []
    lib.leekrl_build_options_init(ctypes.byref(options))
    if skew is not None:
        options.skew = skew
    if tilt is not None:
        options.tilt = tilt
    if lib.leekrl_action_catalog_create_without(excluded, size, ctypes.byref(catalog)):
        raise RuntimeError("cannot list the actions")
    try:
        pool = lib.leekrl_build_pool_create(catalog)
        if not pool:
            raise RuntimeError("cannot list the items")
        for _ in range(count):
            build = Build()
            semi = semi_random > 0 and rng.random() < semi_random
            draw = lib.leekrl_build_semi_random if semi else lib.leekrl_build_random
            if not draw(pool, ctypes.byref(options), ctypes.byref(state), ctypes.byref(build)):
                raise RuntimeError("cannot draw a build")
            builds.append(("semi-random" if semi else "random", build))
    finally:
        if pool:
            lib.leekrl_build_pool_destroy(pool)
        lib.leekrl_action_catalog_destroy(catalog)
    return builds


def describe(build, data=ROOT):
    """Names and final values of a build."""
    def names(file, key):
        return {entry[key]: entry["name"] for entry in _read(Path(data) / file).values()}

    weapons, chips = names("weapons.json", "item"), names("chips.json", "id")
    components = names("components.json", "id")
    return {"stats": {name: library().leekrl_build_stat(ctypes.byref(build), i)
                      for i, name in enumerate(STATS)},
            "bought": dict(zip(STATS, build.bought)),
            "altered": {s: v for s, v in zip(STATS, build.altered) if v},
            "components": [components[i] for i in build.components],
            "weapons": [weapons[i] for i in build.weapons],
            "chips": [chips[i] for i in build.chips[:build.n_chips]]}
