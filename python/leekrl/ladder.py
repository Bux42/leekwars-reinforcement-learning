"""Elo of fighting AIs and networks, from a round robin.

    python -m leekrl.ladder level1 level2 grid-1:12000 equip-1:10000 --fights 400

Players: classic AIs by name (leekwars-algos-c, see vec.classic_ais), with other settings as
base{key=value,...} (planner{threat=1,candidates=12}), random, idle, or
networks as run:update or a checkpoint's path; a network plays as in training, sampling its
actions, or with /greedy its likeliest ones (grid-1:12000/greedy). /search64 makes it search
with 64 simulations before each decision (see search.py; /rawsearch64 without adding the score
of lives to values, as searches did before); /look51 looks one decision ahead for every legal
action at once, values weighed by 51 (see search.Lookahead); /nowaste forbids it to end its turn
or equip while a cast is legal, to measure what the TP it leaves costs.

Every pair plays fights drawn as in training (known builds for 10% of the sides, half of the
others semi-random), the same fights for the same seed, in twos: the same builds, map and
random numbers, each player on each side. Luck of the draw mostly cancels out within a two. Elo is
fitted on all the results at once (Bradley-Terry, a draw half a win), anchored on the first
player at 1000. Each player's speed: decisions per second while it was deciding, on all the
environment threads together, and time per decision.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .builds import load_known_builds
from .model import Distribution
from .native import ROOT
from .train import Config, chosen, inputs, load_policy, reference_path, world
from .vec import EPISODE_FIELDS, VecEnv, action_table, classic_ais, define_classic_ai, take

# Kinds of actions, as in action_table.
END_TURN, MOVE, CAST_WEAPON, CAST_CHIP, EQUIP = range(5)

THREADS = 16


class Player:
    """A classic AI, or a network with options after its name: /greedy (its likeliest
    actions), /search64 (a search of 64 simulations before each decision, see search.py),
    /nowaste (never ends its turn, nor equips, while a cast is legal: to measure what the
    TP it leaves costs, not to play)."""

    def __init__(self, name, device):
        self.name = name
        base, self.greedy, self.simulations, self.no_waste = name, False, 0, False
        self.raw_search, self.look = False, None
        while True:
            search = re.fullmatch(r"(.+)/(raw)?search(\d+)", base)
            look = re.fullmatch(r"(.+)/look(\d+)", base)
            if base.endswith("/greedy"):
                base, self.greedy = base[:-len("/greedy")], True
            elif base.endswith("/nowaste"):
                base, self.no_waste = base[:-len("/nowaste")], True
            elif look:
                base, self.look = look.group(1), float(look.group(2))
            elif search:
                base, self.simulations = search.group(1), int(search.group(3))
                self.raw_search = bool(search.group(2))
            else:
                break
        if "{" in base:
            define_classic_ai(base)
        self.model = None
        if base not in ("random", "idle", *classic_ais()):
            path = reference_path(base)
            if not path.is_file():
                raise ValueError(f"no player {name!r}: no classic AI or checkpoint by that name")
            self.model, _ = load_policy(path, device)
        elif self.simulations or self.no_waste or self.look is not None:
            raise ValueError(f"{name!r}: /search and /nowaste are for networks")
        self.search = None
        if self.look is not None:
            from .search import Lookahead
            self.search = Lookahead(self.model, beta=self.look)
        if self.simulations:
            from .search import Search
            self.search = Search(self.model, simulations=self.simulations,
                                 score=not self.raw_search)
        if self.no_waste:
            kinds = torch.from_numpy(action_table()[:, 0].astype(np.int64))
            self.kinds = kinds.to(next(self.model.parameters()).device)
        self.base = base
        self.seconds = 0.0
        self.decisions = 0

    @property
    def sight(self):
        return bool(self.model is not None and self.model.settings.get("sight", False))

    def act(self, env, rows, generator):
        began = time.perf_counter()
        if self.search is not None:
            actions = self.search.choose(env, rows, generator)
        elif self.no_waste:
            actions = self.without_waste(env, rows, generator)
        else:
            actions = chosen(self.model if self.model is not None else self.base, env, rows,
                             generator, self.greedy)
        self.seconds += time.perf_counter() - began
        self.decisions += len(rows)
        return actions

    def without_waste(self, env, rows, generator):
        """The network's choice, ending the turn and equipping left out of rows where a
        weapon or chip cast is legal."""
        with torch.no_grad():
            seen = inputs(env, next(self.model.parameters()).device, rows)
            distribution, _ = self.model(seen)
            legal = distribution.legal
            kinds = self.kinds[legal.actions]
            casts = torch.zeros(legal.batch, device=kinds.device).index_add(
                0, legal.rows, ((kinds == CAST_WEAPON) | (kinds == CAST_CHIP)).float())
            ending = ((kinds == END_TURN) | (kinds == EQUIP)) & (casts[legal.rows] > 0)
            narrowed = Distribution(distribution.log_probs.masked_fill(ending, -1e9), legal)
            position = narrowed.best() if self.greedy else narrowed.sample(generator)
        actions, _ = take(env.legal_actions, env.legal_counts, rows)
        return actions[position.numpy()].astype(np.int64)


def elo(names, results, anchor=0):
    """Elo by maximum likelihood, and its standard error. results: (a, b, score of a, fights)."""
    n = len(names)
    rating = np.zeros(n)
    scale = np.log(10) / 400
    for _ in range(2000):
        gradient, hessian = np.zeros(n), np.zeros((n, n))
        for a, b, score, fights in results:
            p = 1 / (1 + np.exp(-scale * (rating[a] - rating[b])))
            g = fights * (score - p) * scale
            h = fights * p * (1 - p) * scale ** 2
            gradient[a] += g
            gradient[b] -= g
            hessian[a, a] += h
            hessian[b, b] += h
            hessian[a, b] -= h
            hessian[b, a] -= h
        keep = [i for i in range(n) if i != anchor]
        step = np.linalg.solve(hessian[np.ix_(keep, keep)] + 1e-9 * np.eye(n - 1),
                               gradient[keep])
        rating[keep] += step
        if np.abs(step).max() < 1e-6:
            break
    error = np.zeros(n)
    error[keep] = np.sqrt(np.diag(np.linalg.inv(hessian[np.ix_(keep, keep)])))
    return rating + 1000, error


def play(players, fights, seed, device, references=0, known_probability=None, mirror=None,
         builds=None):
    """Each pair of players, or with references, only the pairs where one of the first
    references players is. Returns [(a, b, wins, losses, draws)]."""
    pairs = [(a, b) for a in range(len(players)) for b in range(a + 1, len(players))
             if not references or a < references]
    # Environment: a pair, a fight, which side a plays.
    rows = [(p, k) for p in range(len(pairs)) for k in range(fights)]
    envs = len(rows)
    pair = np.array([p for p, _ in rows])
    a_side = np.array([k % 2 for _, k in rows])
    settings = world({**Config().__dict__})
    settings["sight"] = any(player.sight for player in players)
    if known_probability is not None:
        settings["known_probability"] = known_probability
    if mirror is not None:
        settings["mirror"] = mirror
    known = load_known_builds()
    if builds:
        # Known builds by name: one for both sides, or one per side.
        names = [name for name, _, _ in known]
        missing = [name for name in builds if name not in names]
        if missing:
            raise ValueError(f"unknown builds: {', '.join(missing)}")
        settings["known_sides"] = (names.index(builds[0]), names.index(builds[-1]))
    generator = torch.Generator().manual_seed(seed)
    winner = np.full(envs, -2)
    # Fights 2m and 2m + 1 of a pair: the same builds, map and random numbers, sides swapped.
    with VecEnv(envs, threads=THREADS, seed=seed, known_builds=known, paired=True,
                **settings) as env:
        env.reset()
        while (winner == -2).any():
            actions = np.zeros(envs, np.int64)
            playing = winner == -2
            a_turn = env.team == a_side
            for index, player in enumerate(players):
                mine = np.zeros(envs, bool)
                for p, (a, b) in enumerate(pairs):
                    if index == a:
                        mine |= (pair == p) & a_turn
                    elif index == b:
                        mine |= (pair == p) & ~a_turn
                rows_of = np.flatnonzero(mine & playing)
                if len(rows_of):
                    actions[rows_of] = player.act(env, rows_of, generator)
            env.step(actions)
            over = playing & (env.done == 1)
            winner[over] = env.episode[over, EPISODE_FIELDS.index("winner")]
    results = []
    for p, (a, b) in enumerate(pairs):
        mine = pair == p
        wins = int(((winner == a_side) & mine).sum())
        losses = int(((winner >= 0) & (winner != a_side) & mine).sum())
        results.append((a, b, wins, losses, int(mine.sum()) - wins - losses))
    return results


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m leekrl.ladder")
    parser.add_argument("players", nargs="+")
    parser.add_argument("--fights", type=int, default=400, help="per pair of players")
    parser.add_argument("--seed", type=int, default=2_000_003)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--against", default="",
                        help="comma-separated references: the players only play them, and "
                             "they play each other (cheaper than a round robin)")
    parser.add_argument("--known-probability", type=float,
                        help="chance of a known build for each side (training's by default); "
                             "1 for the strongest builds only, whose fights last longer")
    parser.add_argument("--builds", metavar="NAMES",
                        help="known builds by name: one for both sides, or two (team 0, team 1)")
    parser.add_argument("--mirror", type=float,
                        help="chance of a mirror fight, the same build on both sides (0 by "
                             "default); 1 for mirrors only, where only skill tells players "
                             "apart")
    parser.add_argument("--out", help="also write the results as JSON there")
    options = parser.parse_args(arguments)
    if options.fights < 2 or options.fights % 2:
        parser.error("--fights must be even: fights are played in twos, sides swapped")
    references = [name for name in options.against.split(",") if name]
    players = [Player(name, options.device) for name in references + options.players]
    began = time.perf_counter()
    results = play(players, options.fights, options.seed, options.device, len(references),
                   options.known_probability, options.mirror,
                   [name.strip() for name in options.builds.split(",") if name.strip()]
                   if options.builds else None)
    names = [p.name for p in players]
    rating, error = elo(names, [(a, b, (w + d / 2) / (w + l + d), w + l + d)
                                for a, b, w, l, d in results])
    print(f"{len(results)} pairs x {options.fights} fights in "
          f"{time.perf_counter() - began:.0f} s\n")
    print(f"{'player':28s} {'Elo':>6s} {'±':>4s} {'decisions/s':>12s} {'ms/decision':>12s}")
    for i in np.argsort(-rating):
        p = players[i]
        speed = p.decisions / p.seconds if p.seconds else float("inf")
        # The environment's threads decide together: time of one thread per decision.
        cost = p.seconds * (THREADS if p.model is None else 1) / max(p.decisions, 1) * 1000
        print(f"{p.name:28s} {rating[i]:6.0f} {error[i]:4.0f} {speed:12,.0f} {cost:12.3f}")
    print("\nscores (row against column):")
    score = np.full((len(names), len(names)), np.nan)
    for a, b, w, l, d in results:
        score[a, b] = (w + d / 2) / (w + l + d)
        score[b, a] = 1 - score[a, b]
    width = max(len(n) for n in names)
    print(" " * (width + 1) + " ".join(f"{n[:8]:>8s}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:{width}s} " + " ".join("       -" if i == j or np.isnan(score[i, j])
                                         else f"{score[i, j]:8.1%}"
                                         for j in range(len(names))))
    if options.out:
        path = Path(options.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "players": names, "fights": options.fights, "seed": options.seed,
            "elo": dict(zip(names, rating.round(1).tolist())),
            "error": dict(zip(names, error.round(1).tolist())),
            "results": [{"a": names[a], "b": names[b], "wins": w, "losses": l, "draws": d}
                        for a, b, w, l, d in results]}, indent=1), "utf-8")


if __name__ == "__main__":
    main()
