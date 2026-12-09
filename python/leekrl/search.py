"""Monte Carlo tree search guided by a network: its actor's probabilities as priors, its
critic's value at the leaves. Works with any network that plays (see train.inputs).

At each decision, for every fight at once, the search builds a tree of what may follow.
A simulation goes down the tree, at each node to the child with the best

    Q + c x P x sqrt(N) / (1 + n)

where Q is the child's mean value for the team deciding there, normalized to [0, 1] over
the values seen in the tree, P its prior, N the visits of the node and n those of the
child; an unvisited child counts its node's value minus fpu. At the first child that does
not exist yet, the path is played on a copy of the fight (VecEnv.branch), and the network
gives the priors and the value of the decision found there. The value is added to every
node of the path, as seen by the team deciding at each.

Open loop: a node is a sequence of actions. Each simulation plays it again from the real
fight with random numbers of its own, so values average over the dice, and the search
never sees the real future draws. An action that other dice make illegal stops the path
there; the value of where it stopped counts, and the tree does not grow.

Fights are taken as zero-sum: a win is +1, a loss -1, a draw 0. After the simulations, the
most visited action is played.

The trees live in C (include/leekrl/search.h); the network and the copies of fights here.
"""

import ctypes

import numpy as np
import torch

from .native import library
from .vec import BRANCH_STATUSES

DECISION, STOPPED, OVER = (BRANCH_STATUSES.index(name) for name in ("decision", "stopped",
                                                                      "over"))


def score_of(floats):
    """The score of lives of specs/Rewards.md (difference between the teams, for the acting
    entity's team), from observations: 0.30 x life / total life + 0.10 per leek, 0.01 + 0.01 x
    life / total life per summon. The rewards count total life against the one at the start
    of the fight, which observations do not give: equal here, so erosion and vitality are
    left out."""
    from .model import ENTITIES, ENTITY_SIZE, ENTITY_START
    blocks = floats[:, ENTITY_START:ENTITY_START + ENTITIES * ENTITY_SIZE].reshape(
        len(floats), ENTITIES, ENTITY_SIZE).astype(np.float64)
    present, ally, leek, life = blocks[:, :, 0] > 0, blocks[:, :, 1] > 0, \
        blocks[:, :, 2] > 0, blocks[:, :, 16]
    worth = np.where(leek, 0.30 * life + 0.10, 0.01 + 0.01 * life) * present
    return (np.where(ally, worth, -worth)).sum(1)


# What an ended fight is worth to the winner, on the scale of value + score: the win and,
# roughly, the score it ends with (most of a leek's life share, and its total life).
WON = 1.2


def pointer(array, kind):
    return array.ctypes.data_as(ctypes.POINTER(kind))


class Search:
    """A player: a network that searches before each decision. simulations per decision,
    c weighs the priors against the values found, fpu lowers the value of unvisited
    children."""

    def __init__(self, model, simulations=64, c=1.5, fpu=0.1, score=True):
        """score: add to each value the score of lives of the decision it values (see
        score_of). The value head learns returns shaped by that score, which are the
        outcome minus the score at the decision: without it, values of decisions where more
        damage has been dealt are too low by that damage."""
        self.model, self.simulations, self.c, self.fpu = model, simulations, c, fpu
        self.score = score
        self.settings = model.settings
        self.device = next(model.parameters()).device
        self._lib = library()
        self._trees = self._lib.leekrl_search_create()
        if not self._trees:
            raise MemoryError("cannot create the trees of a search")

    def __del__(self):
        if getattr(self, "_trees", None):
            self._lib.leekrl_search_destroy(self._trees)
            self._trees = None

    def parameters(self):
        return self.model.parameters()

    def evaluate(self, env, rows, original):
        """For some rows: teams, values for team 0, numbers of legal actions, then those
        actions (catalog indices) and their priors, one row after the other."""
        from .train import inputs
        with torch.no_grad():
            seen = inputs(env, self.device, rows)
            distribution, value = self.model(seen)
        legal = seen.legal
        counts = legal.sizes.numpy().astype(np.int32)
        teams = env.team[rows].astype(np.int32)
        values = value.double().cpu().numpy()
        if self.score:
            values = values + score_of(env.floats[rows])
        values = np.where(teams == 0, values, -values)
        symmetries = np.repeat(env.symmetry[rows], counts)
        actions = original[symmetries, legal.actions.cpu().numpy()].astype(np.int32)
        priors = distribution.probs.float().cpu().numpy()
        return teams, values, counts, actions, priors

    def choose(self, env, rows, generator):
        """Actions of the environments' rows, as in their legal lists. The trees stay until
        the next call (see root)."""
        lib, trees = self._lib, self._trees
        rows = np.asarray(rows)
        n = len(rows)
        original = env.original_actions()
        teams, values, counts, actions, priors = self.evaluate(env, rows, original)
        if not lib.leekrl_search_start(trees, n, self.c, self.fpu,
                                       pointer(teams, ctypes.c_int32),
                                       pointer(values, ctypes.c_double),
                                       pointer(counts, ctypes.c_int32),
                                       pointer(actions, ctypes.c_int32),
                                       pointer(priors, ctypes.c_float)):
            raise MemoryError("cannot start the trees of a search")
        seeds = torch.randint(1, 2 ** 62, (self.simulations, n), generator=generator,
                              dtype=torch.int64).numpy().astype(np.uint64)
        starts = np.zeros(n + 1, np.int32)
        capacity = n * (self.simulations + 2)
        paths = np.zeros(capacity, np.int32)
        for simulation in range(self.simulations):
            length = lib.leekrl_search_select(trees, pointer(starts, ctypes.c_int32),
                                              pointer(paths, ctypes.c_int32), capacity)
            if length < 0:
                raise MemoryError("the paths of a search do not fit")
            branches = env.branch_flat(rows, starts, paths[:length], seeds[simulation])
            status = branches.status[:n]
            values = np.zeros(n)
            over = status == OVER
            winners = branches.winner[:n]
            won = WON if self.score else 1.0
            values[over] = np.where(winners[over] < 0, 0.0,
                                    np.where(winners[over] == 0, won, -won))
            decided = np.flatnonzero(~over)
            grow = np.zeros(n, np.uint8)
            new_teams, new_counts = np.zeros(n, np.int32), np.zeros(n, np.int32)
            actions, priors = np.zeros(1, np.int32), np.zeros(1, np.float32)
            if len(decided):
                teams, found, counts, actions, priors = self.evaluate(branches, decided,
                                                                      original)
                values[decided] = found
                # Only decisions reached by the whole path grow the trees.
                growing = status[decided] == DECISION
                grow[decided[growing]] = 1
                new_teams[decided] = teams
                new_counts[decided] = np.where(growing, counts, 0)
                keep = np.repeat(growing, counts)
                actions = np.ascontiguousarray(actions[keep])
                priors = np.ascontiguousarray(priors[keep])
                if not len(actions):
                    actions, priors = np.zeros(1, np.int32), np.zeros(1, np.float32)
            if not lib.leekrl_search_update(trees, pointer(grow, ctypes.c_uint8),
                                            pointer(new_teams, ctypes.c_int32),
                                            pointer(values, ctypes.c_double),
                                            pointer(new_counts, ctypes.c_int32),
                                            pointer(actions, ctypes.c_int32),
                                            pointer(priors, ctypes.c_float)):
                raise MemoryError("cannot grow the trees of a search")
        best = np.zeros(n, np.int32)
        lib.leekrl_search_best(trees, pointer(best, ctypes.c_int32))
        return self.turned(env)[env.symmetry[rows], best].astype(np.int64)

    def root(self, tree):
        """Actions (catalog indices) and visits of the root of a tree of the last choice."""
        capacity = 1 << 15
        actions, visits = np.zeros(capacity, np.int32), np.zeros(capacity, np.int32)
        count = self._lib.leekrl_search_root(self._trees, tree,
                                             pointer(actions, ctypes.c_int32),
                                             pointer(visits, ctypes.c_int32), capacity)
        if count < 0:
            raise IndexError(f"no tree {tree}")
        return actions[:count], visits[:count]

    def turned(self, env):
        """(8, actions): the index in legal lists of each catalog action, by symmetry."""
        if getattr(self, "_turned", None) is None:
            original = env.original_actions()
            table = np.zeros_like(original)
            for symmetry in range(len(original)):
                table[symmetry][original[symmetry]] = np.arange(original.shape[1])
            self._turned = table
        return self._turned
