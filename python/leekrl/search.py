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
"""

import math

import numpy as np
import torch

from .vec import BRANCH_STATUSES


class Node:
    __slots__ = ("team", "actions", "priors", "visits", "totals", "children", "value")

    def __init__(self, team, actions, priors, value):
        self.team = team                    # deciding here
        self.actions = actions              # catalog indices
        self.priors = priors
        self.visits = np.zeros(len(actions), np.int64)
        self.totals = np.zeros(len(actions))  # sums of values for team 0
        self.children = [None] * len(actions)
        self.value = value                  # of the network, for team 0


class Tree:
    __slots__ = ("root", "low", "high")

    def __init__(self, root):
        self.root = root
        self.low, self.high = root.value, root.value

    def seen(self, value):
        self.low, self.high = min(self.low, value), max(self.high, value)


DECISION, STOPPED, OVER = (BRANCH_STATUSES.index(name) for name in ("decision", "stopped",
                                                                      "over"))


class Search:
    """A player: a network that searches before each decision. simulations per decision,
    c weighs the priors against the values found, fpu lowers the value of unvisited
    children."""

    def __init__(self, model, simulations=64, c=1.5, fpu=0.1):
        self.model, self.simulations, self.c, self.fpu = model, simulations, c, fpu
        self.settings = model.settings
        self.device = next(model.parameters()).device

    def parameters(self):
        return self.model.parameters()

    def evaluate(self, env, rows=None):
        """Priors (catalog indices and probabilities, per row) and values for team 0."""
        from .train import inputs
        with torch.no_grad():
            seen = inputs(env, self.device, rows)
            distribution, value = self.model(seen)
        probs = distribution.probs.float().cpu().numpy()
        value = value.float().cpu().numpy()
        legal = seen.legal
        starts = legal.starts.numpy()
        sizes = legal.sizes.numpy()
        actions = legal.actions.cpu().numpy()
        original = env.original_actions() if hasattr(env, "original_actions") else \
            self.original
        rows = np.arange(len(sizes)) if rows is None else rows
        result = []
        for k, row in enumerate(rows):
            part = slice(starts[k], starts[k] + sizes[k])
            team = int(env.team[row])
            result.append((team, original[env.symmetry[row]][actions[part]], probs[part],
                           float(value[k]) if team == 0 else -float(value[k])))
        return result

    def choose(self, env, rows, generator):
        """Actions of the environments' rows, as in their legal lists."""
        self.original = env.original_actions()
        roots = [Tree(Node(*evaluated)) for evaluated in self.evaluate(env, rows)]
        for tree in roots:
            tree.root.visits[:] = 0
        seeds = torch.randint(1, 2 ** 62, (self.simulations, len(rows)), generator=generator,
                              dtype=torch.int64).numpy()
        for simulation in range(self.simulations):
            paths, leaves = [], []
            for tree in roots:
                path, steps = self.descend(tree)
                paths.append([int(node.actions[i]) for node, i in steps])
                leaves.append(steps)
            branches = env.branch(np.asarray(rows), paths, seeds[simulation].astype(np.uint64))
            values = np.zeros(len(rows))
            decided = np.flatnonzero(branches.status[:len(rows)] != OVER)
            evaluated = self.evaluate(branches, decided) if len(decided) else []
            found = dict(zip(decided.tolist(), evaluated))
            for k, (tree, steps) in enumerate(zip(roots, leaves)):
                status = int(branches.status[k])
                if status == OVER:
                    winner = int(branches.winner[k])
                    values[k] = 0.0 if winner < 0 else (1.0 if winner == 0 else -1.0)
                else:
                    team, actions, priors, value = found[k]
                    values[k] = value
                    if status == DECISION and steps:
                        node, i = steps[-1]
                        node.children[i] = Node(team, actions, priors, value)
                self.backup(tree, steps, values[k])
        result = np.zeros(len(rows), np.int64)
        turned = self.turned(env)
        for k, (tree, row) in enumerate(zip(roots, rows)):
            root = tree.root
            best = max(range(len(root.actions)),
                       key=lambda i: (root.visits[i], root.priors[i]))
            result[k] = turned[env.symmetry[row]][root.actions[best]]
        return result

    def turned(self, env):
        original = env.original_actions()
        table = np.zeros_like(original)
        for symmetry in range(len(original)):
            table[symmetry][original[symmetry]] = np.arange(original.shape[1])
        return table

    def descend(self, tree):
        """The path to a child that does not exist yet: (node, child) pairs."""
        node, steps = tree.root, []
        span = tree.high - tree.low
        while True:
            sign = 1.0 if node.team == 0 else -1.0
            total = node.visits.sum()
            mean = np.where(node.visits > 0, node.totals / np.maximum(node.visits, 1),
                            node.value - sign * self.fpu)
            q = sign * mean
            if span > 1e-9:
                q = (q - (sign * tree.low if sign > 0 else -tree.high)) / span
            else:
                q = np.full_like(q, 0.5)
            scores = q + self.c * node.priors * math.sqrt(total + 1) / (1 + node.visits)
            i = int(np.argmax(scores))
            steps.append((node, i))
            child = node.children[i]
            if child is None:
                return steps[-1][0], steps
            node = child

    def backup(self, tree, steps, value):
        for node, i in steps:
            node.visits[i] += 1
            node.totals[i] += value
        tree.seen(value)
