"""Self-play training.

    python -m leekrl.train --name first-run --updates 1000

Every setting of Config is an option. Metrics go to runs/<name>/metrics.jsonl, and to
Weights & Biases with --wandb online (or offline).

To stop early, press Ctrl+C, or create a file named "stop" in runs/<name>: the current
update is finished, and a checkpoint is saved.
"""

import argparse
import copy
import json
import os
import random
import re
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch

from .builds import load_known_builds
from .model import Inputs, Legal, Policy
from .native import ROOT
from .ppo import Rollout, update
from .vec import (EPISODE_FIELDS, REWARD_PARTS, TRIMS, WAIT, VecEnv, classic_ais,
                  define_classic_ai, take)


@dataclass
class Config:
    name: str = "run"
    seed: int = 1
    updates: int = 1000
    # Environment
    envs: int = 1024
    steps: int = 32                # decisions per environment and update
    env_threads: int = 16
    known_builds: str = ""         # file, builds/known_builds.json by default
    known_probability: float = 0.1
    semi_random: float = 0.5       # share of the other builds drawn semi-random
    tilt: float = 1.0              # how much semi-random builds lean toward their items
    skew: float = 2.0
    trim: str = "harmful"          # casts masked: nothing, useless, or harmful ones too
    face_enemy: bool = True        # turn the world so that the enemy leek is always there
    repeat_moves: bool = False     # allow moving right after a move
    sight: bool = True             # the cells from which the enemy leek can be seen
    mirror: float = 0.0            # share of fights with the same build on both sides
    opponent: str = "self"         # self, or random, idle, or a classic AI: not learned
    opponent_share: float = 1.0    # environments against it; the others play themselves
    # Past versions as opponents, not learned from: checkpoints (run:update or paths),
    # separated by commas. past_share of the environments face one of them, drawn again
    # every past_every updates. Not with an opponent other than self.
    past: str = ""
    past_share: float = 0.25
    past_every: int = 50
    # The run's own checkpoints join the past versions as it saves them (once it has one).
    past_self: bool = False
    # Reward settings (see reward.h) as name=value, separated by commas: for instance
    # life=0,total_life=0 leaves the score of lives out.
    rewards: str = ""
    # Network
    branch: int = 128
    hidden: int = 256
    layers: int = 2
    mask_input: bool = True
    entities: str = "set"          # flat (in the floats, by slot) or set (one network each)
    map: str = "grid"              # sum (a vector per cell held) or grid (and convolutions)
    grid_channels: int = 32        # of the grid's convolutions
    grid_layers: int = 3
    items: str = "names"           # names (one vector each) or described (from the game data)
    # 0: a value of one number; else a distribution over that many values (HL-Gauss, see
    # ppo.hl_gauss_loss), whose cross-entropy is far larger than a squared error: lower
    # value_weight with it.
    value_bins: int = 0
    # flat (one output per action), pair (item x cell), or target (a small network that
    # sees the situation, the item and the target cell)
    head: str = "target"
    # PPO
    gamma: float = 0.999
    lam: float = 0.95
    learning_rate: float = 3e-4
    anneal: bool = False           # learning rate down to 0
    epochs: int = 2
    minibatch: int = 2048
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.003
    max_grad_norm: float = 0.5
    target_kl: float = 0.0         # stop an update's epochs above it, 0 to disable
    # Share of the decisions learned from at each update: those whose advantage is the
    # farthest from the mean (Straka et al. 2026, Generals.io). 1 learns from all.
    keep: float = 1.0
    # An average of the weights, kept beside them: at each update it moves this share of the
    # way toward them, 1 - ema (0.999: about the last 1,000 updates). Saved with each
    # checkpoint as checkpoint_<update>_ema.pt, which plays like any checkpoint. 0: none.
    ema: float = 0.0
    # Learning from a lookahead (see search.Lookahead): on this share of the decisions, every
    # legal action is played on a copy of the fight and valued; the network learns toward the
    # improved policy (log-probabilities + look_beta x normalized values), weighed by
    # look_weight. The actions played stay the network's own. 0: none.
    look_share: float = 0.0
    look_beta: float = 51.0
    look_weight: float = 1.0       # also weighs the search's visits, below
    # Learning from a tree search (see search.Search): at the first decision of each update,
    # this share of the environments searches with search_simulations; the network learns
    # toward the visits of each root, weighed by look_weight. Its actions stay its own. 0: none.
    search_simulations: int = 0
    search_rows: float = 0.5
    # Visits raised to 1 / temperature as targets; 0: only the most visited action, the one
    # the search plays. With few simulations, visits are flatter than the network's own policy.
    search_temperature: float = 1.0
    # visits (raised to 1 / temperature), or gumbel: Gumbel AlphaZero's improved policy, the
    # network's own where the search found nothing (see search.Search.gumbel).
    search_target: str = "visits"
    search_scale: float = 0.02     # gumbel: how far values move the policy (mctx: 0.1)
    # Learn only where the search's target disagrees with the network's likeliest action:
    # elsewhere, targets only push the policy's sharpness around.
    search_disagreements: bool = False
    # Run
    device: str = "auto"           # auto: cuda if available, else cpu
    torch_threads: int = 8
    tf32: bool = True              # faster, slightly rounded multiplications on GPU
    deterministic: bool = False
    eval_every: int = 100          # updates between evaluations, 0 to disable
    eval_fights: int = 200
    # Also with the network taking its likeliest actions: eval_greedy/<opponent>_<figure>.
    # eval/ is sampled, as in training.
    eval_greedy: bool = True
    # Separated by commas: idle, random, level1 and level2 (classic AIs, see
    # leekrl/scripted.h), or networks that do not learn, as run:update
    # (runs/<run>/checkpoint_<update>.pt) or a checkpoint's path.
    eval_opponents: str = "idle"
    save_every: int = 50
    peek_every: int = 0            # updates between pages showing fights, 0 to disable
    peek_fights: int = 2
    resume: str = ""               # checkpoint to continue from
    # A new run starting from the weights of a checkpoint that fit this network (by name and
    # shape), the others as initialized; init_skip leaves out parameters whose names start
    # with one of these, separated by commas (value: a fresh value head).
    init: str = ""
    init_skip: str = ""
    # Resuming refuses known builds that changed since the checkpoint, unless this is set.
    allow_other_builds: bool = False
    wandb: str = "disabled"        # disabled, offline or online
    wandb_project: str = "leekwars-rl"


def world(config):
    """Settings of the environment, from those of a run, as a dictionary. Those that older
    runs do not give are what they did."""
    old = {"known_probability": 0.01, "semi_random": 0.0, "tilt": 1.0, "skew": 2.0, "trim": "useless", "face_enemy": False,
           "repeat_moves": True, "sight": False, "mirror": 0.0}
    return {name: config.get(name, value) for name, value in old.items()}


def seed_everything(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.torch_threads)
    torch.backends.cuda.matmul.allow_tf32 = config.tf32
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def pinned(shape, dtype):
    """Arrays that are sent faster to the GPU."""
    return torch.zeros(shape, dtype=torch.from_numpy(np.zeros(1, dtype)).dtype,
                       pin_memory=True).numpy()


def allocator(device):
    return pinned if torch.device(device).type == "cuda" else np.zeros


def inputs(env, device, rows=None):
    """What the network needs, copied from the environment's current arrays."""
    sight = sight_sizes = None
    if rows is None:
        legal, sizes, held, held_sizes = (env.legal_actions, env.legal_counts, env.held,
                                          env.held_counts)
        floats, place = env.floats, env.place
        if env.sight is not None:
            sight, sight_sizes = env.sight, env.sight_counts
    else:
        legal, sizes = take(env.legal_actions, env.legal_counts, rows)
        held, held_sizes = take(env.held, env.held_counts, rows)
        floats, place = env.floats[rows], env.place[rows]
        if env.sight is not None:
            sight, sight_sizes = take(env.sight, env.sight_counts, rows)
    if sight is not None:
        sight, sight_sizes = torch.tensor(sight, device=device), torch.tensor(sight_sizes)
    return Inputs(torch.tensor(floats, device=device), torch.tensor(place, device=device),
                  torch.tensor(held, device=device), torch.tensor(held_sizes),
                  Legal(torch.tensor(legal, device=device), torch.tensor(sizes)),
                  sight=sight, sight_sizes=sight_sizes)


def random_actions(env, rows, generator):
    """A uniform legal action for some environments."""
    legal, sizes = take(env.legal_actions, env.legal_counts, rows)
    uniform = torch.rand(len(sizes), generator=generator, dtype=torch.float64).numpy()
    return legal[sizes.cumsum() - sizes + (uniform * sizes).astype(np.int64)].astype(np.int64)


def scripted(opponent, env, rows, generator):
    """Actions of an opponent that does not learn: random, idle (ends its turns), or a
    classic AI (see vec.classic_ais)."""
    if opponent == "random":
        return random_actions(env, rows, generator)
    if opponent in classic_ais():
        return env.scripted(opponent, rows)
    return np.zeros(len(rows), np.int64)


def chosen(player, env, rows, generator, greedy=False):
    """Actions of a player, scripted, a network, or a search (see search.py), for some
    environments."""
    if isinstance(player, str):
        return scripted(player, env, rows, generator)
    if hasattr(player, "choose"):
        return player.choose(env, rows, generator)
    with torch.no_grad():
        seen = inputs(env, next(player.parameters()).device, rows)
        distribution, _ = player(seen)
        position = distribution.best() if greedy else distribution.sample(generator)
        legal, _ = take(env.legal_actions, env.legal_counts, rows)
        return legal[position.numpy()].astype(np.int64)


class Fights:
    """Figures of finished fights, averaged since the last report."""

    def __init__(self):
        self.total = 0
        self.rows, self.parts = [], []

    def collect(self, env):
        over = env.done == 1
        if over.any():
            self.rows.append(env.episode[over].copy())
            self.parts.append(env.end_rewards[over].copy())
            self.total += int(over.sum())

    def report(self):
        if not self.rows:
            return {"fights/total": self.total}
        rows = np.concatenate(self.rows)
        ends = np.concatenate(self.parts)
        self.rows, self.parts = [], []
        column = {name: rows[:, i] for i, name in enumerate(EPISODE_FIELDS)}
        winner = column["winner"].astype(int)
        life = np.stack([column["life_0"], column["life_1"]], 1)
        won = winner >= 0
        result = {
            "fights/total": self.total,
            "fights/finished": len(rows),
            "fights/turns": column["turns"].mean(),
            "fights/draws": (winner == -1).mean(),
            "fights/team_0_wins": (winner == 0).mean(),
            "fights/team_1_wins": (winner == 1).mean(),
            "fights/end_life": life.mean(),
            "fights/actions": (column["actions_0"] + column["actions_1"]).mean() / 2,
            # Per team, its summons included. Ending a turn is not an action.
            "fights/actions_per_turn": ((column["actions_0"] + column["actions_1"]).sum() / 2
                                        / max(column["turns"].sum(), 1)),
            "fights/decisions": (column["decisions_0"] + column["decisions_1"]).mean() / 2,
            "fights/redrawn_maps": column["redrawn"].mean(),
        }
        if won.any():
            result["fights/winner_life"] = life[won, winner[won]].mean()
            result["fights/winner_actions"] = np.where(
                winner == 0, column["actions_0"], column["actions_1"])[won].mean()
        for i, name in enumerate(REWARD_PARTS):
            if name in ("outcome", "duration", "actions"):
                result[f"rewards/end_{name}"] = ends[:, :, i].mean()
        # How known builds fare against random ones.
        known = np.stack([column["known_0"], column["known_1"]], 1) > 0
        mixed = known[:, 0] != known[:, 1]
        if mixed.any():
            side = known[:, 1].astype(int)
            result["fights/known_vs_random_wins"] = (winner == side)[mixed].mean()
            result["fights/known_vs_random"] = int(mixed.sum())
        return {name: float(value) for name, value in result.items()}


def reward_settings(text):
    """Reward settings written name=value, separated by commas, as a dictionary."""
    settings = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, equal, value = item.partition("=")
        if not equal:
            raise ValueError(f"reward setting {item!r}: name=value expected")
        settings[name.strip()] = float(value)
    return settings


def collect(env, model, rollout, config, generator, fights, against=None):
    """Fill the rollout. Returns the value of the decisions that follow it. against: a past
    network that plays in some environments (config.past_share), else the opponent of the
    config, if any."""
    device = next(model.parameters()).device
    parts = np.zeros(len(REWARD_PARTS))
    opponent_fights, opponent_wins = 0, 0.0
    spent = dict.fromkeys(("network", "opponent", "look", "environment"), 0.0)
    looker = searcher = None
    if config.look_share > 0:
        from .search import Lookahead, improved_policy
        looker = Lookahead(model, beta=config.look_beta)
    if config.search_simulations > 0:
        from .search import Search
        searcher = Search(model, simulations=config.search_simulations)
    share = config.past_share
    if against is None and config.opponent != "self":
        against, share = config.opponent, config.opponent_share
    for t in range(rollout.steps):
        began = time.perf_counter()
        with torch.no_grad():
            distribution, rollout.estimates[t] = model(rollout.save(t, env))
            position = distribution.sample(generator)
            rollout.log_probs[t] = distribution.log_probs[position.to(rollout.device)]
            rollout.choices[t] = (position - distribution.legal.starts).to(rollout.device)
        actions = env.legal_actions[position.numpy()].astype(np.int64)
        spent["network"] += time.perf_counter() - began
        began = time.perf_counter()
        if against is not None:
            # The first environments face it, on alternate sides: what is learned on one does
            # not carry to the other. Only where it decides is it asked: it can be costly.
            facing = np.arange(env.envs) < round(share * env.envs)
            side = np.arange(env.envs) % 2
            other = facing & (env.team != side)
            rows = np.flatnonzero(other)
            if len(rows):
                actions[rows] = chosen(against, env, rows, generator)
            rollout.trained[t] = ~other
        spent["opponent"] += time.perf_counter() - began
        began = time.perf_counter()
        if looker is not None:
            drawn = torch.rand(env.envs, generator=generator, dtype=torch.float64).numpy()
            rows = np.flatnonzero((drawn < config.look_share) & rollout.trained[t])
            if len(rows):
                _, owner, log_probs, normalized = looker.improved(env, rows, generator)
                policy = improved_policy(owner, log_probs, normalized, config.look_beta)
                # Where those rows' legal actions are among all of them.
                counts = env.legal_counts.astype(np.int64)
                starts = np.cumsum(counts) - counts
                mine = counts[rows]
                where = np.repeat(starts[rows] - (np.cumsum(mine) - mine), mine) + \
                    np.arange(mine.sum())
                full = np.zeros(len(env.legal_actions), np.float32)
                full[where] = policy
                rollout.save_targets(t, rows, full)
        if searcher is not None and t == 0:
            drawn = torch.rand(env.envs, generator=generator, dtype=torch.float64).numpy()
            rows = np.flatnonzero((drawn < config.search_rows) & rollout.trained[t])
            if len(rows):
                searcher.choose(env, rows, generator)
                counts = env.legal_counts.astype(np.int64)
                starts = np.cumsum(counts) - counts
                mine = counts[rows]
                where = np.repeat(starts[rows] - (np.cumsum(mine) - mine), mine) + \
                    np.arange(mine.sum())
                full = np.zeros(len(env.legal_actions), np.float32)
                full[where] = searcher.targets(env, rows, config.search_temperature,
                                               gumbel=config.search_target == "gumbel",
                                               scale=config.search_scale)
                if config.search_disagreements:
                    # Where the target's likeliest action is the network's own, nothing.
                    best = distribution.best().numpy()
                    keep = np.array([starts[r] + int(np.argmax(full[starts[r]:starts[r] + counts[r]]))
                                     != best[r] for r in rows], bool)
                    for r in rows[~keep]:
                        full[starts[r]:starts[r] + counts[r]] = 0
                    rows = rows[keep]
                if len(rows):
                    rollout.save_targets(t, rows, full)
        spent["look"] += time.perf_counter() - began
        began = time.perf_counter()
        env.step(actions)
        spent["environment"] += time.perf_counter() - began
        fights.collect(env)
        if against is not None:
            over = facing & (env.done == 1)
            winner = env.episode[over, EPISODE_FIELDS.index("winner")]
            opponent_fights += int(over.sum())
            opponent_wins += float(((winner == side[over]) + 0.5 * (winner == -1)).sum())
        parts += np.abs(env.rewards).mean(0)
    with torch.no_grad():
        _, value = model(inputs(env, device))
    rollout.finish(env, value.cpu().numpy(), config.gamma, config.lam)
    result = {f"rewards/mean_abs_{name}": float(total / rollout.steps)
              for name, total in zip(REWARD_PARTS, parts) if name in ("life", "total_life",
                                                                      "summons")}
    # Where collecting goes: inference and sampling, the opponent's decisions, the steps.
    result.update({f"time/collect_{name}": value for name, value in spent.items()})
    if opponent_fights:
        # Its score against the opponent in training, a draw half a win: noisy, see eval/.
        result["opponent/fights"] = opponent_fights
        result["opponent/score"] = opponent_wins / opponent_fights
    return result


def evaluate(model, config, known, fights, seed, opponents=("random",), greedy=False):
    """Fights of the model against each opponent: random, idle, or another model.

    The model plays team 0 in half of them. Returns, for each opponent, the shares of wins,
    losses and draws. All the fights are played side by side, one per environment:
    counting the first ones to finish would favor short ones.
    """
    envs = fights * len(opponents)
    faced = np.arange(envs) % len(opponents)
    side = np.arange(envs) // len(opponents) % 2
    generator = torch.Generator().manual_seed(seed)
    playing = np.ones(envs, bool)
    winner, turns = np.zeros(envs, int), np.zeros(envs)
    device = next(model.parameters()).device
    settings = world(asdict(config))
    # Lists that one network needs, and the others ignore.
    settings["sight"] = any(getattr(player, "settings", {}).get("sight", False)
                            for player in (model, *opponents))
    with VecEnv(envs, threads=config.env_threads, seed=seed, known_builds=known,
                allocate=allocator(device), **settings) as env:
        env.reset()
        while playing.any():
            mine = env.team == side
            actions = np.full(envs, WAIT)
            for i, player in enumerate((model, *opponents)):
                rows = np.flatnonzero(playing & (mine if i == 0 else
                                                 ~mine & (faced == i - 1)))
                if len(rows):
                    actions[rows] = chosen(player, env, rows, generator, greedy)
            env.step(actions)
            over = playing & (env.done == 1)
            winner[over] = env.episode[over, EPISODE_FIELDS.index("winner")]
            turns[over] = env.episode[over, EPISODE_FIELDS.index("turns")]
            playing &= ~over
    return [{"wins": float((winner == side)[faced == i].mean()),
             "losses": float((winner == 1 - side)[faced == i].mean()),
             "draws": float((winner == -1)[faced == i].mean()),
             "turns": float(turns[faced == i].mean())} for i in range(len(opponents))]


SCRIPTED = ("idle", "random", *classic_ais())


def reference_path(name):
    """The checkpoint of an evaluation opponent: run:update, or a path."""
    match = re.fullmatch(r"([\w.-]+):(\d+)", name)
    if match:
        return ROOT / "runs" / match.group(1) / f"checkpoint_{int(match.group(2)):06d}.pt"
    return Path(name)


def opponent(name, device, data_hash, face_enemy):
    """An evaluation opponent: its name if scripted, else its network, which must play the
    same game in the same world."""
    if name in SCRIPTED:
        return name
    path = reference_path(name)
    if not path.is_file():
        raise ValueError(f"evaluation opponent {name!r}: no checkpoint at {path}")
    model, data = load_policy(path, device)
    if data["data_hash"] != data_hash:
        raise ValueError(f"evaluation opponent {name!r} was trained with other game data")
    if world(data["config"])["face_enemy"] != face_enemy:
        raise ValueError(f"evaluation opponent {name!r} was trained in a world turned "
                         "otherwise")
    return model


def commit():
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Log:
    """Metrics to a file, to the console, and to Weights & Biases if asked."""

    def __init__(self, config, folder, details):
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "config.json", "w", encoding="utf8") as file:
            json.dump({**asdict(config), **details}, file, indent=2)
        self.file = open(folder / "metrics.jsonl", "a" if config.resume else "w",
                         encoding="utf8")
        self.run = None
        if config.wandb != "disabled":
            # No crash report to W&B's own servers, above all when offline.
            os.environ.setdefault("WANDB_ERROR_REPORTING", "false")
            import wandb
            # A resumed run goes on in the same W&B run: its id is kept in the run's folder.
            kept = folder / "wandb_id.txt"
            known_id = kept.read_text("utf8").strip() if config.resume and kept.is_file() \
                else None
            self.run = wandb.init(project=config.wandb_project, name=config.name,
                                  mode=config.wandb, dir=str(folder),
                                  config={**asdict(config), **details},
                                  id=known_id, resume="allow" if known_id else None,
                                  # Neither email, computer name nor paths.
                                  settings=wandb.Settings(
                                      host="-", email="-", disable_git=True,
                                      x_disable_meta=True, x_disable_machine_info=True))
            kept.write_text(self.run.id, "utf8")

    def write(self, step, metrics):
        self.file.write(json.dumps({"update": step, **metrics}) + "\n")
        self.file.flush()
        if self.run:
            self.run.log(metrics, step=step)
        shown = {name.split("/")[-1]: metrics[name] for name in (
            "fights/total", "fights/turns", "fights/draws", "fights/actions_per_turn", "ppo/entropy",
            "ppo/explained_variance", "time/decisions_per_second", "eval/idle_wins",
            "eval/idle_turns", "eval/random_wins") if name in metrics}
        print(f"update {step}  " + "  ".join(f"{k} {v:.3g}" for k, v in shown.items()),
              flush=True)

    def close(self):
        self.file.close()
        if self.run:
            self.run.finish()


class Stopper:
    """Says when to stop: Ctrl+C, or a file named "stop" in the run's folder."""

    def __init__(self, folder):
        self.file = folder / "stop"
        self.asked = False
        self.file.unlink(missing_ok=True)

    def __enter__(self):
        # Signals can only be handled by the main thread.
        self.main = threading.current_thread() is threading.main_thread()
        if self.main:
            self.previous = signal.signal(signal.SIGINT, self._interrupt)
        return self

    def _interrupt(self, *_):
        if self.asked:
            raise KeyboardInterrupt     # the second time, at once
        self.asked = True
        print("stopping after this update (Ctrl+C again to abort)", flush=True)

    def __bool__(self):
        return self.asked or self.file.exists()

    def __exit__(self, *_):
        if self.main:
            signal.signal(signal.SIGINT, self.previous)
        self.file.unlink(missing_ok=True)


def save(path, model, optimizer, config, step, details, decisions, fights, rng=None):
    """A checkpoint; without optimizer (the average of the weights), one that only plays.
    rng: the random streams of training (see random_states), for a faithful resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "settings": model.settings,
                "optimizer": optimizer.state_dict() if optimizer else {},
                "config": asdict(config),
                "update": step, "decisions": decisions, "fights": fights, **details,
                **({"rng": rng} if rng is not None else {})},
               temporary)
    os.replace(temporary, path)


def builds_fingerprint(path=None):
    """A hash of the files of known builds that training reads (see builds.known_files)."""
    import hashlib
    from .builds import known_files
    digest = hashlib.sha256()
    for file in known_files(path or None):
        digest.update(Path(file).name.encode())
        digest.update(Path(file).read_bytes())
    return digest.hexdigest()[:16]


def random_states(generator):
    """The random streams of training, but the environment's (its fights in progress are not
    saved: a resumed run starts new ones), in a form checkpoints keep."""
    name, keys, position, gauss, cached = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [name, keys.tolist(), int(position), int(gauss), float(cached)],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "generator": generator.get_state()}


def restore_random_states(states, generator):
    random.setstate(tuple(states["python"][:1]) + (tuple(states["python"][1]),)
                    + tuple(states["python"][2:]))
    name, keys, position, gauss, cached = states["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, gauss, cached))
    # On the CPU, wherever the checkpoint was loaded.
    torch.set_rng_state(states["torch"].cpu())
    if states["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in states["cuda"]])
    generator.set_state(states["generator"].cpu())


def load_policy(path, device="cpu"):
    """The network of a checkpoint, ready to play."""
    data = torch.load(path, map_location=device, weights_only=True)
    model = Policy(**data["settings"]).to(device)
    model.load_state_dict(data["model"])
    return model.eval(), data


def train(config, folder=None):
    """Returns the model and the metrics of each update."""
    if config.device == "auto":
        config = replace(config, device="cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(config.device)
    resumed = torch.load(config.resume, map_location=device, weights_only=True) \
        if config.resume else None
    # A resumed run draws new fights and numbers, not those of its start again.
    seed = (config.seed + 1_000_003 * (resumed["update"] if resumed else 0)) % 2 ** 31
    seed_everything(replace(config, seed=seed))
    known = load_known_builds(config.known_builds or None)
    folder = Path(folder) if folder else ROOT / "runs" / config.name
    generator = torch.Generator().manual_seed(seed)
    env = VecEnv(config.envs, threads=config.env_threads, seed=seed,
                 known_builds=known, allocate=allocator(device),
                 rewards=reward_settings(config.rewards), **world(asdict(config)))
    # What a resume checks: the game data, the known builds, the environment's settings.
    details = {"data_hash": env.data_hash, "commit": commit(),
               "known_names": env.known_names,
               "known_hash": builds_fingerprint(config.known_builds),
               "world": world(asdict(config)), "rewards": reward_settings(config.rewards)}
    model = Policy(env.actions, env.float_count, config.branch, config.hidden,
                   config.mask_input, config.head, config.layers, config.sight,
                   config.entities, config.map, config.grid_channels,
                   config.grid_layers, config.items, config.value_bins).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5,
                                 fused=True)
    start = decisions = 0
    fights = Fights()
    if config.resume:
        data = resumed
        # What older ones do not say.
        settings = {"layers": 2, "sight": False, "entities": "flat", "map": "sum",
                    "grid_channels": 32, "grid_layers": 3, "items": "names",
                    "value_bins": 0, "value_low": -2.0, "value_high": 2.0,
                    **data["settings"]}
        if data["data_hash"] != env.data_hash or settings != model.settings:
            raise ValueError("the checkpoint was made with other game data or another network")
        if world(data["config"])["face_enemy"] != config.face_enemy:
            raise ValueError("the checkpoint was made with the world turned otherwise")
        if data.get("known_hash") not in (None, details["known_hash"]) and \
                not config.allow_other_builds:
            raise ValueError("the known builds changed since the checkpoint; "
                             "--allow-other-builds to go on with the new ones")
        before = {**data.get("world", {}), "rewards": data.get("rewards")}
        now = {**details["world"], "rewards": details["rewards"]}
        changed = {name: (before[name], value) for name, value in now.items()
                   if before.get(name) is not None and before[name] != value}
        if changed:
            print(f"resume: environment settings changed since the checkpoint "
                  f"(before, now): {changed}", flush=True)
        model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        # The optimizer's state brings back the learning rate it was saved with: this run's
        # own setting applies (annealing, if asked, sets it again at each update).
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
        start, decisions, fights.total = data["update"], data["decisions"], data["fights"]
    if config.init:
        if config.resume:
            raise ValueError("--init starts a new run: not with --resume")
        data = torch.load(reference_path(config.init), map_location=device, weights_only=True)
        if data["data_hash"] != env.data_hash:
            raise ValueError("--init: the checkpoint was made with other game data")
        skip = tuple(name for name in config.init_skip.split(",") if name)
        own = model.state_dict()
        taken = {name: value for name, value in data["model"].items()
                 if name in own and own[name].shape == value.shape
                 and not name.startswith(skip)}
        model.load_state_dict(taken, strict=False)
        print(f"--init: {len(taken)} of {len(own)} tensors from {config.init}", flush=True)
    average = None
    if config.ema:
        # From the average saved with the checkpoint resumed, if any, else from its weights.
        average = copy.deepcopy(model).eval().requires_grad_(False)
        kept = Path(config.resume).with_name(Path(config.resume).stem + "_ema.pt") \
            if config.resume else None
        if kept is not None and kept.is_file():
            average.load_state_dict(torch.load(kept, map_location=device,
                                               weights_only=True)["model"])
    log = Log(config, folder, details)
    opponents = [name for name in config.eval_opponents.split(",") if name]
    players = [opponent(name, device, env.data_hash, config.face_enemy) for name in opponents]
    rollout = Rollout(env, config.steps, device,
                      targets=config.look_share > 0 or config.search_simulations > 0)
    history = []
    past = [name for name in config.past.split(",") if name]
    against = None
    env.reset()
    if resumed is not None and resumed.get("rng"):
        # Last, once setting up has drawn what it draws: the streams go on where they were.
        restore_random_states(resumed["rng"], generator)
    try:
        with Stopper(folder) as stop:
            for step in range(start + 1, config.updates + 1):
                if config.anneal:
                    for group in optimizer.param_groups:
                        group["lr"] = config.learning_rate * (1 - (step - 1) / config.updates)
                if (past or config.past_self) and (step - start - 1) % config.past_every == 0:
                    pool = past + ([str(path) for path in sorted(folder.glob("checkpoint_*.pt"))
                                    if not path.stem.endswith("_ema")]
                                   if config.past_self else [])
                    # Loaded at each draw, not kept: a long run has many.
                    against = opponent(pool[int(torch.randint(len(pool), (1,),
                                                              generator=generator))],
                                       device, env.data_hash, config.face_enemy) \
                        if pool else None
                began = time.perf_counter()
                before = fights.total
                rollout.trained[:] = True
                try:
                    rewards = collect(env, model, rollout, config, generator, fights, against)
                except RuntimeError as error:
                    # A fight the environment cannot go on with: rare, it must not end a
                    # run. Every fight starts again, and this update is skipped.
                    print(f"update {step}: {error}; every fight starts again", flush=True)
                    with open(folder / "errors.txt", "a", encoding="utf8") as file:
                        file.write(f"update {step}: {error}\n")
                    env.reset()
                    continue
                collected = time.perf_counter()
                result = update(model, optimizer, rollout, config, generator)
                if average is not None:
                    with torch.no_grad():
                        for mean, now in zip(average.state_dict().values(),
                                             model.state_dict().values()):
                            if mean.is_floating_point():
                                mean.lerp_(now, 1 - config.ema)
                            else:
                                mean.copy_(now)
                ended = time.perf_counter()
                decisions += config.steps * config.envs
                metrics = {f"ppo/{name}": value for name, value in asdict(result).items()}
                metrics["ppo/learning_rate"] = optimizer.param_groups[0]["lr"]
                metrics.update(rewards)
                finished = fights.total - before
                metrics.update(fights.report())
                metrics.update({
                    "time/decisions": decisions,
                    "time/decisions_per_second": config.steps * config.envs / (ended - began),
                    "time/fights_per_second": finished / (ended - began),
                    "time/collect_seconds": collected - began,
                    "time/update_seconds": ended - collected})
                last = step == config.updates or bool(stop)
                if opponents and config.eval_every and (step % config.eval_every == 0 or last):
                    began = time.perf_counter()
                    # The same fights each time, to compare.
                    for greedy in (False, True) if config.eval_greedy else (False,):
                        prefix = "eval_greedy" if greedy else "eval"
                        for label, result in zip(opponents, evaluate(
                                model, config, known, config.eval_fights, 1_000_003, players,
                                greedy=greedy)):
                            for name, value in result.items():
                                metrics[f"{prefix}/{label}_{name}"] = value
                    metrics["time/eval_seconds"] = time.perf_counter() - began
                log.write(step, metrics)
                history.append(metrics)
                if config.save_every and (step % config.save_every == 0 or last):
                    save(folder / f"checkpoint_{step:06d}.pt", model, optimizer, config, step,
                         details, decisions, fights.total, random_states(generator))
                    if average is not None:
                        save(folder / f"checkpoint_{step:06d}_ema.pt", average, None, config,
                             step, details, decisions, fights.total)
                if config.peek_every and (step % config.peek_every == 0 or last):
                    # The same maps and builds each time, to compare.
                    from . import peek
                    model_cpu = model if config.device == "cpu" else copy.deepcopy(model).cpu()
                    peek.write(folder / f"peek_{step:06d}.html",
                               peek.record(model_cpu, config.peek_fights, 1_000_033, known,
                                           **world(asdict(config))),
                               f"{config.name}, update {step}, against itself")
                if last:
                    if step < config.updates:
                        print(f"stopped after update {step}", flush=True)
                    break
    finally:
        log.close()
        env.close()
    return model, history


def parse(arguments=None):
    """The Config of a command line. With --resume, the run goes on as it was: its settings
    are those saved with the checkpoint, but for the options given here."""
    parser = argparse.ArgumentParser(prog="python -m leekrl.train")
    for field in fields(Config):
        option = "--" + field.name.replace("_", "-")
        # Options not given stay out, to tell them from those given.
        if field.type in (bool, "bool"):
            parser.add_argument(option, action=argparse.BooleanOptionalAction,
                                default=argparse.SUPPRESS)
        else:
            kind = {"int": int, "float": float, "str": str}.get(field.type, field.type)
            parser.add_argument(option, type=kind, default=argparse.SUPPRESS)
    given = vars(parser.parse_args(arguments))
    settings = asdict(Config())
    if given.get("resume"):
        try:
            saved = torch.load(given["resume"], map_location="cpu", weights_only=True)["config"]
        except (OSError, KeyError) as error:
            parser.error(f"--resume: cannot read {given['resume']}: {error}")
        settings.update({name: value for name, value in saved.items() if name in settings})
        # What started the run is done.
        settings.update(init="", init_skip="")
    config = Config(**{**settings, **given})
    if "{" in config.opponent:
        try:
            define_classic_ai(config.opponent)
        except ValueError as error:
            parser.error(f"--opponent: {error}")
    if config.opponent not in ("self", "random", "idle", *classic_ais()):
        parser.error(f"--opponent must be self, random, idle or a classic AI "
                     f"({', '.join(classic_ais())})")
    if (config.past or config.past_self) and config.opponent != "self":
        parser.error("--past and --past-self need --opponent self")
    if (config.past or config.past_self) and not (0 < config.past_share <= 1
                                                  and config.past_every >= 1):
        parser.error("--past-share must be in (0, 1], --past-every at least 1")
    # Checked now: a missing one would only fail when drawn, deep into the run.
    missing = [name for name in config.past.split(",") if name and name not in SCRIPTED
               and not reference_path(name).is_file()]
    if missing:
        parser.error(f"--past: no checkpoint for {', '.join(missing)}")
    if not 0 < config.keep <= 1:
        parser.error("--keep must be in (0, 1]")
    if not 0 <= config.ema < 1:
        parser.error("--ema must be in [0, 1)")
    if not 0 <= config.look_share <= 1:
        parser.error("--look-share must be in [0, 1]")
    if config.search_target not in ("visits", "gumbel"):
        parser.error("--search-target must be visits or gumbel")
    if config.search_simulations < 0 or not 0 < config.search_rows <= 1:
        parser.error("--search-simulations must be 0 or more, --search-rows in (0, 1]")
    try:
        reward_settings(config.rewards)
    except ValueError as error:
        parser.error(f"--rewards: {error}")
    if not 0 < config.opponent_share <= 1:
        parser.error("--opponent-share must be in (0, 1]")
    if config.trim not in TRIMS:
        parser.error(f"--trim must be one of {', '.join(TRIMS)}")
    if config.grid_channels < 1 or config.grid_layers < 1:
        parser.error("--grid-channels and --grid-layers must be at least 1")
    if config.layers < 1:
        parser.error("--layers must be at least 1")
    for name in filter(None, config.eval_opponents.split(",")):
        if name not in SCRIPTED and not reference_path(name).is_file():
            parser.error(f"--eval-opponents: {name!r} is neither idle, random, level1, level2, nor a "
                         "checkpoint (run:update or a path)")
    if config.items not in ("names", "described"):
        parser.error("--items must be names or described")
    if config.map not in ("sum", "grid"):
        parser.error("--map must be sum or grid")
    if config.entities not in ("flat", "set"):
        parser.error("--entities must be flat or set")
    if config.head not in ("flat", "pair", "target"):
        parser.error("--head must be flat, pair or target")
    if config.wandb not in ("disabled", "offline", "online"):
        parser.error("--wandb must be disabled, offline or online")
    return config


if __name__ == "__main__":
    train(parse())
