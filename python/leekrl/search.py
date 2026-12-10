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


class Lookahead:
    """A player that looks one decision ahead, for every legal action at once: each action is
    played on a copy of the fight (all of a decision's copies with the same random numbers),
    and the network values where it leads, the score of lives added (see Search). The
    action played is the best by

        log-probability of the network + beta x value, normalized over the decision to [0, 1]

    as Gumbel AlphaZero's improved policy with completed values (Danihelka et al. 2022), every
    action visited once; their default weighs values by 51 then. One batched evaluation per
    decision instead of a simulation after another: far cheaper than Search."""

    def __init__(self, model, beta=51.0, chunk=2048):
        self.model, self.beta, self.chunk = model, beta, chunk
        self.settings = model.settings
        self.device = next(model.parameters()).device

    def parameters(self):
        return self.model.parameters()

    def improved(self, env, rows, generator):
        """For some rows: the flat legal actions (as in env.legal_actions), their rows, the
        network's log-probabilities, and the normalized values of where they lead."""
        from .train import inputs
        rows = np.asarray(rows)
        with torch.no_grad():
            seen = inputs(env, self.device, rows)
            distribution, _ = self.model(seen)
        log_probs = distribution.log_probs.float().cpu().numpy()
        counts = seen.legal.sizes.numpy().astype(np.int64)
        turned = seen.legal.actions.cpu().numpy()
        owner = np.repeat(np.arange(len(rows)), counts)
        original = env.original_actions()
        paths = original[env.symmetry[rows][owner], turned].astype(np.int32)
        seeds = torch.randint(1, 2 ** 62, (len(rows),), generator=generator,
                              dtype=torch.int64).numpy().astype(np.uint64)[owner]
        branches = env.branch_flat(rows[owner], np.arange(len(paths) + 1, dtype=np.int32),
                                   paths, seeds)
        n = len(paths)
        status, winner = branches.status[:n], branches.winner[:n]
        team = env.team[rows][owner].astype(np.int32)
        values = np.zeros(n)
        over = status == OVER
        values[over] = np.where(winner[over] < 0, 0.0,
                                np.where(winner[over] == team[over], WON, -WON))
        decided = np.flatnonzero(status == DECISION)
        for start in range(0, len(decided), self.chunk):
            part = decided[start:start + self.chunk]
            with torch.no_grad():
                _, value = self.model(inputs(branches, self.device, part))
            found = value.double().cpu().numpy() + score_of(branches.floats[part])
            values[part] = np.where(branches.team[part] == team[part], found, -found)
        stopped = np.flatnonzero(status == STOPPED)
        values[stopped] = np.nan                       # rare: valued as the decision's worst
        # Normalized over each decision to [0, 1].
        low = np.full(len(rows), np.inf)
        high = np.full(len(rows), -np.inf)
        np.minimum.at(low, owner, np.nan_to_num(values, nan=np.inf))
        np.maximum.at(high, owner, np.nan_to_num(values, nan=-np.inf))
        span = np.where(high > low, high - low, 1.0)
        normalized = np.nan_to_num((values - low[owner]) / span[owner], nan=0.0)
        legal_flat = take_rows(env, rows)
        return legal_flat, owner, log_probs, normalized

    def choose(self, env, rows, generator):
        legal_flat, owner, log_probs, normalized = self.improved(env, rows, generator)
        score = log_probs + self.beta * normalized
        best = np.full(len(rows), -np.inf)
        np.maximum.at(best, owner, score)
        first = np.full(len(rows), -1)
        for i in np.flatnonzero(score == best[owner])[::-1]:
            first[owner[i]] = i
        return legal_flat[first].astype(np.int64)


def improved_policy(owner, log_probs, normalized, beta):
    """Gumbel AlphaZero's improved policy, every action visited once: over each decision
    (owner), softmax of log-probability + beta x normalized value. Flat like its inputs."""
    score = log_probs + beta * normalized
    decisions = int(owner.max()) + 1 if len(owner) else 0
    best = np.full(decisions, -np.inf)
    np.maximum.at(best, owner, score)
    weights = np.exp(score - best[owner])
    total = np.zeros(decisions)
    np.add.at(total, owner, weights)
    return weights / total[owner]


def take_rows(env, rows):
    """The flat legal actions of some rows, as env.legal_actions holds them."""
    from .vec import take
    actions, _ = take(env.legal_actions, env.legal_counts, rows)
    return actions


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

    def root_stats(self, tree):
        """Mean values (for the team deciding at the root) and priors of a root's edges, in
        the order of root()."""
        capacity = 1 << 15
        means, priors = np.zeros(capacity), np.zeros(capacity, np.float32)
        count = self._lib.leekrl_search_root_stats(self._trees, tree,
                                                   pointer(means, ctypes.c_double),
                                                   pointer(priors, ctypes.c_float), capacity)
        if count < 0:
            raise IndexError(f"no tree {tree}")
        return means[:count], priors[:count]

    def gumbel(self, tree, c_visit=50.0, c_scale=0.1):
        """The improved policy of Gumbel AlphaZero at a root (Danihelka et al. 2022, scales of
        mctx): softmax of log-prior + (c_visit + most visits) x c_scale x completed value,
        normalized over the root. Unvisited actions are valued at the visits' mean value:
        they keep their prior's share, and only what the search found moves the policy."""
        actions, visits = self.root(tree)
        means, priors = self.root_stats(tree)
        visited = visits > 0
        mixed = (visits * means)[visited].sum() / visits[visited].sum() if visited.any() \
            else float(means.mean())
        q = np.where(visited, means, mixed)
        span = q.max() - q.min()
        normalized = (q - q.min()) / span if span > 0 else np.zeros_like(q)
        logits = np.log(np.maximum(priors.astype(np.float64), 1e-12)) + \
            (c_visit + visits.max()) * c_scale * normalized
        weights = np.exp(logits - logits.max())
        return actions, weights / weights.sum()

    def targets(self, env, rows, temperature=1.0, gumbel=False, scale=0.1):
        """After choose(env, rows, ...): each row's visits at its root, as shares, over its
        legal actions in the order of env.legal_actions (flat, row after row). Visits are
        raised to 1 / temperature first; temperature 0 keeps only the most visited action,
        the one the search plays (the first one on ties). With gumbel, the improved policy
        of gumbel() instead, values weighed by scale."""
        rows = np.asarray(rows)
        original = env.original_actions()
        legal, counts = take_rows(env, rows), env.legal_counts[rows].astype(np.int64)
        result = np.zeros(len(legal))
        start = 0
        for tree, row in enumerate(rows):
            mine = original[env.symmetry[row], legal[start:start + counts[tree]]]
            actions, visits = self.gumbel(tree, c_scale=scale) if gumbel else self.root(tree)
            seen = dict(zip(actions.tolist(), visits.tolist()))
            share = np.array([seen.get(int(a), 0) for a in mine], np.float64)
            if gumbel:
                pass
            elif temperature <= 0:
                best = np.zeros_like(share)
                if share.max() > 0:
                    best[int(np.argmax(share))] = 1.0
                share = best
            elif temperature != 1:
                share = share ** (1.0 / temperature)
            total = share.sum()
            result[start:start + counts[tree]] = share / total if total > 0 else \
                1.0 / max(counts[tree], 1)
            start += counts[tree]
        return result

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
