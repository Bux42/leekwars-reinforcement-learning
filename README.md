# Leek Wars Reinforcement Learning

C project using two Git submodules: `leekwars-generator-c`, the fight generator, and
`leekwars-algos-c`, classic fighting AIs written in C.

Clone with the submodules:

```sh
git clone --recurse-submodules https://github.com/Bux42/leekwars-reinforcement-learning.git
```

For an existing checkout, initialize it with:

```sh
git submodule update --init --recursive
```

The generator's `rl` branch holds the RL-only changes and starts from
`java-parity`. Pure parity fixes belong on `java-parity`, then get merged into
`rl`. Normal checkouts use the commit recorded by this repository.

## Build and test

Requires a C99 compiler, CMake 3.20 or newer, and initialized submodules.

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## Environment interface

`leekrl/env.h` defines a Gymnasium-style interface for environments with
fixed-size float observations and discrete actions. An environment supplies
reset and step callbacks; the wrapper validates observations, rewards and
action masks and rejects illegal actions. Reset takes an explicit seed.

Each successful step reports reward, `terminated` and `truncated` separately.
The final observation remains available after either ending so a learner can
bootstrap a truncation that is not also a termination. A completed or failed
environment must be reset before another step. The environment borrows
callback context; the caller owns it.

### Leek Wars starter scenario

`leekrl/leekwars.h` supplies a generator-backed 1v1 environment against an idle
opponent. Each learner turn chooses wait, approach or fire. Observations
contain turn, health, cells, TP and MP; they are raw values, not the full game
state. Register a supported weapon with the generator before creating the
environment. See `tests/test_leekwars_training.c` for a working setup.

Wins and losses reward +1 and -1; a turn-limit draw rewards 0 and terminates
the episode. The adapter replays the complete fight at every step because the
generator currently runs fights synchronously. This is a correctness-first
prototype, not a high-throughput implementation. It uses only the low 31 bits
of each seed and does not support concurrent generator use or registry changes.

### Fixed actions and masks

`leekrl/actions.h` provides reusable action descriptors for movement
destinations, weapon casts, chip casts and ending a turn. Targets are relative
to the acting entity in generator coordinates. `leekrl_action_cast_layout` builds a
deterministically ordered list of range/launch-type offsets from an attack;
for example, an inline range of 1–6 yields 24 slots. Add movement and end-turn
slots separately.

At each decision, `leekrl_action_catalog_mask` (or `leekrl_action_mask` for any
list of actions) checks the current state, inventory,
resources, cooldowns, range, line of sight and applicable generator rules.
Recompute after every action. `leekrl_action_execute` rechecks and executes
the selected action; return from the generator's AI callback to end a turn.
A valid cast need not hit an entity or have a useful effect:
`leekrl_action_catalog_trimmed_mask` leaves out useless casts, and those that can only
harm their own team or help the enemy (see `adr/observation.md`). Summons require
registered templates. They get an AI, so they play turns of their own.

`leekrl_action_catalog_create` builds a fixed catalog from **all currently
registered** weapons and chips: end turn, 840 movement destinations, then weapons
and chips ordered by item ID, with each item's offsets ordered by dy then dx, then
equipping each weapon without casting it (1 TP), last so that the other indices stay.
Register the complete intended item set before creating catalogs. Catalogs
created from the same definitions have identical indices regardless of
equipment. Unequipped items are masked. Adding or changing definitions changes
the catalog and can invalidate saved models. Chips that only awakening plants
own are left out, since plants are scripted.

Movement slots cover all offsets with Manhattan distance 1 through 20.
The mask requires a free destination and a traversable path no longer than
both the actor's current MP and 20 steps; execution follows a shortest path.
This is a **per-action limit**, not a cap on the actor's MP. With more than
20 MP, destinations requiring over 20 path steps cannot be selected in one
action, though multiple movement actions can still spend the remaining MP.
Changing this limit changes action indices and invalidates saved models.

The generator's C data loaders are stubs. When `weapons.json`, `chips.json`,
`summons.json` and `components.json` are present at the project root, CMake uses
Python 3 to validate them with the standard `json` module and generate a C snapshot in
the build directory. Python is only needed for generation, not at runtime.
The supplied files are a snapshot; their provenance and currentness are not
verified. Confirm redistribution rights before sharing them.

Call `leekrl_item_snapshot_register` from `leekrl/item_snapshot.h` before
creating battles or action catalogs. It requires empty weapon, chip **and**
summon registries; the generator cannot enumerate summons to verify this.
Destroy all battles first, then call `leekrl_item_snapshot_clear`. Do not
modify registries or run generator sessions concurrently. Registration errors
are reported through its error buffer. `LEEKRL_HAS_ITEM_SNAPSHOT` is defined
when the files were available at CMake configure time.

The snapshot hash returned by `leekrl_item_snapshot_hash` identifies the
exact input bytes. Keep it with trained models: changing the data may change
action indices. Weapon equipment IDs come from JSON `item`, not record `id`.
If any files are absent, the core library builds without a snapshot; add all
four files and reconfigure to enable it.

The current generator limits entity inventories to 32 chips, even though the
game's equipment model is not inherently limited to that number.

### Multi-action battle environment

`leekrl/battle.h` provides a separate 1v1 environment against an idle
opponent. Each step executes one legal movement or cast, or ends the turn, for
the learner's leek or one of its summons: observation and mask are those of the
entity whose turn it is. Movement and casts can be chained within one turn.
Create two `LwEntityInfo`
builds, initialize `leekrl_battle_options`, then create a battle. Create the
Gym wrapper with `leekrl_battle_observation_size`, the count from
`leekrl_battle_catalog`, and `leekrl_battle_callbacks`. See
`tests/test_battle.c` for an end-to-end example including PPO collection.
Different builds can use separate battle contexts with the same item
registries and therefore the same action indices.

Observations follow `specs/Observation.md` and are written by
`leekrl/observation.h`: floats, and one category byte per map cell. The generic
environment only handles floats, so the battle appends the map as floats. A
situation the layout cannot represent fails the step: see `leekrl_battle_error`.

Rewards follow `specs/Rewards.md` and are written by `leekrl/reward.h`; the parts of
the last one are available with `leekrl_battle_reward_parts`. Turn-limit
draws terminate; a configurable decision limit truncates with a valid final
observation and mask for bootstrapping. Seeds use their low 31 bits.

The fight stays suspended between steps, so a step only executes its own action
(`lw_fight_step_*` in the submodule's `lw_fight.h`). Registries and item definitions must
remain unchanged while contexts are in use. For self-play and random builds, see
the batched environment below.

`tests/test_stepping.c` plays random fights through the engine's AI callback,
step by step, and through clones, and requires identical results. Pass a fight
count and a first seed to run more: `test_stepping 5000 1`.

### Batched self-play environment

`leekrl/vec.h` plays many 1v1 fights side by side with several threads, the agent
controlling both teams. Finished fights are replaced at once, with drawn builds or,
for 10% of the sides by default, a known build. Half of the drawn builds are random, the
other half semi-random (`semi_random`, see Builds). Results depend on the seed and the
actions, never on the number of threads.

`python/leekrl` wraps it, with NumPy arrays written directly by C:

```python
from leekrl import VecEnv, load_known_builds

env = VecEnv(256, seed=1, known_builds=load_known_builds())
env.reset()
env.floats, env.legal_actions, env.legal_counts  # the latter are lists, see VecEnv
env.step(actions)  # one legal action per environment
```

By default the world is turned to face the enemy, casts that are useless or can only harm
their team are not legal, nor are moves right after a move; equipping a weapon is only legal
when no cast is, and ends the turn: see `adr/observation.md`.

Rewards belong to the previous decision of the team that decides now: see `vec.h`.
The package looks for the C library under `build*/`, or at `LEEKRL_LIBRARY`. Known
builds are read from `builds/known_builds.json` and `builds/unusual_builds.json`, together,
and picked from that merged list; `known_builds.example.json` shows the format, where
characteristics include components. An altered component is written
`{"name": ..., "stats": {...}}`, with what the alteration adds or removes.
`python -m leekrl.top_builds --count 100` overwrites `known_builds.json` with the loadouts
of the best leeks in their last 1v1 fight, from the Leek Wars API; hand-written builds
belong in `unusual_builds.json`.
`python -m leekrl.import_build https://leekwars.com/leek/131073` adds the build of a public
leek, read from the Leek Wars API (`--name`, `--weight`, `--replace`). Without argument, it adds
the loadout of the clipboard instead, as the copy button of a fight report gives it (a file
or the JSON text work too).
Loadouts also have forgotten weapons, which the API leaves out of a leek's weapons.

### Training

PyTorch, NumPy, and W&B if used, must be installed. From the project root, after building:

```sh
set PYTHONPATH=python
python -m leekrl.train --name first-run --updates 1000
```

Every setting of `Config` in `python/leekrl/train.py` is an option. Runs go to
`runs/<name>`: settings, `metrics.jsonl` and checkpoints. `--deterministic` gives identical
results for identical settings on the same machine. `--wandb online` sends metrics and
settings to Weights & Biases, after `wandb login`, without the email, computer name or
paths W&B normally adds; `--wandb offline` keeps them in the run folder. To stop early,
press Ctrl+C or create a file named `stop` in the run's folder: the current update is
finished and a checkpoint saved, to continue with `--resume`.

`--eval-opponents idle,long-2:10000` evaluates every `--eval-every` updates against the
idle opponent and the checkpoint of update 10000 of `long-2` (or a checkpoint's path),
always on the same fights: its `eval/long-2:10000_wins` measures runs on the same scale.
`eval/` plays the network as in training, sampling its actions; `eval_greedy/` plays it,
and opponent networks, taking their likeliest actions (`--no-eval-greedy` to skip). `level1`,
`level2`, `planner` and `greedy` are classic AIs, from `leekwars-algos-c` (see its README);
with other settings, `greedy{per_tp=0.5}`. `peek --greedy` shows fights played that way.

`python -m leekrl.ladder level1 greedy equip-1:10000 --fights 400` fits the Elo of classic AIs
and networks from a round robin, with each one's time per decision; `--against` plays only
against some references, to compare many variants cheaply.
New runs see, by default, the cells from which the enemy leek can be seen (`--no-sight`
to leave them out): see `specs/Observation.md`.

The network's size is set by `--branch` (width of what each kind of input becomes),
`--hidden` and `--layers`.

`python -m leekrl.peek --checkpoint runs/first-run/checkpoint_000050.pt` writes a local
HTML page to step through fights: what the network receives, decoded, and what it makes of
it. `--peek-every 50` writes one regularly during training. With `--viewer OUTPUT`, the
fights are also written for the Leek Wars fight viewer: a new `OUTPUT/<random id>/` folder
each, with `fight.json` (the generator's format) and `logs.json` (what the network thought
at each decision).

`python -m leekrl.show_builds` writes another one about the random builds of training fights.
`python -m leekrl.dump_builds --count 1000` writes them as JSON (`runs/builds.json`), known
and semi-random builds among them as often as in training, with everything about each: see
its docstring.

### Builds

`leekrl/build.h` draws random legal level 301 builds, reproducible from a 64-bit
state, validates builds and converts them to generator entities. Capital costs
mirror the game client's `costs.ts`. `leekrl_build_options` sets how specialized
builds are and which characteristics receive capital.

Semi-random builds (`leekrl_build_semi_random`) draw their weapons and chips first, then
lean the rest toward them, from the game data and rules alone: components that another
one dominates are rarer, higher level weapons a little likelier, capital goes more to the
characteristics the items scale with and to TP, less to those no item uses. The tilt of
the options sets how much, from 0 (as random builds) to 10; 1 by default.

`leekrl/rules.h` lists the items excluded from 1v1 fights.

### Plants

Awakening plants (corn, chilli pepper) act in the middle of other entities'
actions. They are not controlled by the agent: `leekrl/plant_ai.h` documents
the deterministic script they follow, for both sides. From the agent's point of
view, what a plant does is part of the action that awakened it.

## Masked PPO

`leekrl/ppo.h` provides a seeded, one-hidden-layer policy/value network, masked
categorical sampling, trajectory storage, generalized advantage estimation
(GAE), and clipped PPO updates. The implementation uses full-batch gradient
descent; it is not a drop-in replacement for Stable-Baselines3 MaskablePPO.
The value head can evaluate a final observation without an action mask.

`leekrl/collect.h` connects the environment to the learner. Reset the
environment, create a collector and trajectory with matching dimensions, then
collect transitions, compute GAE, update PPO and clear the trajectory for the
next rollout. The collector converts float observations to doubles, preserves
the mask used for each action and resets completed episodes with successive
seeds. It distinguishes termination from truncation when bootstrapping. See
`tests/test_collect.c` for a complete training loop and error checks.
