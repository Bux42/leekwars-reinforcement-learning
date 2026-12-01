"""What each item of the action space is, from the game data (weapons.json, chips.json), as
numbers a network can read: the same facts the game shows any player.

Items are in the order of the observation and of the action table: weapons sorted by item
id, then chips sorted by item id.
"""

import ctypes
import json
from pathlib import Path

import numpy as np

from .native import ROOT, library

LAUNCH_TYPES = (1, 2, 3, 4, 7)
AREAS = 15                       # area ids 1 to 15
CATEGORIES = 10                  # chip type, 0 for weapons
EFFECT_IDS = 65                  # effect ids up to 64
EFFECT_TYPES = 10                # the effects' own type field
EFFECTS = 8                      # at most, passive effects included


def _read(path):
    with open(path, encoding="utf-8-sig") as file:
        return list(json.load(file).values())


def _bits(value, count):
    return [float((value >> k) & 1) for k in range(count)]


def item_ids():
    """Item ids of the weapons and of the chips, in the order of the observation."""
    from .vec import action_table
    table = action_table()
    weapons = np.zeros(table[table[:, 0] == 2, 1].max() + 1, np.int32)
    chips = np.zeros(table[table[:, 0] == 3, 1].max() + 1, np.int32)
    pointer = ctypes.POINTER(ctypes.c_int32)
    if not library().leekrl_vec_items(weapons.ctypes.data_as(pointer),
                                      chips.ctypes.data_as(pointer)):
        raise RuntimeError("cannot list the items")
    return weapons, chips


def describe_items(data=ROOT):
    """For each item: properties (items x STATIC), and for each of its effects (passive ones
    included) its id (items x EFFECTS, 0 where none) and numbers (items x EFFECTS x VALUES)."""
    weapons, chips = item_ids()
    by_item = {w["item"]: w for w in _read(Path(data) / "weapons.json")}
    by_id = {c["id"]: c for c in _read(Path(data) / "chips.json")}
    items = [by_item[i] for i in weapons] + [by_id[i] for i in chips]
    statics, ids, values = [], [], []
    for k, item in enumerate(items):
        weapon = k < len(weapons)
        uses = item.get("max_uses", -1)
        cooldown = item.get("cooldown", 0)
        static = [float(weapon), item["cost"] / 10, item["min_range"] / 10,
                  item["max_range"] / 10, float(item["los"]),
                  float(uses < 0), max(uses, 0) / 5,
                  float(cooldown < 0), max(cooldown, 0) / 10,
                  item.get("initial_cooldown", 0) / 10, float(item.get("team_cooldown", False)),
                  float(item.get("forgotten", False))]
        static += [float(item["launch_type"] == t) for t in LAUNCH_TYPES]
        static += [float(item["area"] == a) for a in range(1, AREAS + 1)]
        static += [float(item.get("type", 0) == t) for t in range(CATEGORIES)]
        effects = ([(e, 0.0) for e in item["effects"]] +
                   [(e, 1.0) for e in item.get("passive_effects", [])])
        if len(effects) > EFFECTS:
            raise ValueError(f"item {item['name']!r} has more than {EFFECTS} effects")
        row_ids, row_values = [0] * EFFECTS, [[0.0] * VALUES for _ in range(EFFECTS)]
        for slot, (effect, passive) in enumerate(effects):
            if not 0 < effect["id"] < EFFECT_IDS:
                raise ValueError(f"item {item['name']!r}: unknown effect {effect['id']}")
            low, spread, turns = effect["value1"], effect["value2"], effect["turns"]
            row_ids[slot] = effect["id"]
            row_values[slot] = ([low / 100, spread / 100, np.log1p(max(low, 0)) / 6,
                                 float(turns < 0), max(turns, 0) / 10, passive] +
                                _bits(effect["targets"], 5) + _bits(effect["modifiers"], 5) +
                                [float(effect.get("type", 0) == t) for t in range(EFFECT_TYPES)])
        statics.append(static)
        ids.append(row_ids)
        values.append(row_values)
    return (np.array(statics, np.float32), np.array(ids, np.int64),
            np.array(values, np.float32))


VALUES = 6 + 5 + 5 + EFFECT_TYPES
STATIC = 12 + len(LAUNCH_TYPES) + AREAS + CATEGORIES
