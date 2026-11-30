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
    """What is known of a decision. Children's figures are kept up to date as values come
    back, so that going down costs a few operations on arrays."""
    __slots__ = ("team", "actions", "priors", "visits", "totals", "means", "bonus",
                 "explore", "total", "children", "value")

    def __init__(self, team, actions, priors, value, c, fpu):
        self.team = team                    # deciding here
        self.actions = actions              # catalog indices
        self.priors = priors
        self.value = value                  # of the network, for team 0
        mine = value if team == 0 else -value
        n = len(actions)
        # Lists for what is updated one child at a time: much faster than array elements.
        self.visits = [0] * n
        self.totals = [0.0] * n             # sums of values, for the team deciding here
        self.means = np.full(n, mine - fpu)  # for that team; unvisited: the node's - fpu
        self.bonus = (c * priors).tolist()
        self.explore = c * priors           # c x prior / (1 + visits)
        self.total = 0
        self.children = [None] * n

    def add(self, i, value):
        """A value for team 0 came back through child i."""
        visits = self.visits[i] + 1
        self.visits[i] = visits
        total = self.totals[i] + (value if self.team == 0 else -value)
        self.totals[i] = total
        self.means[i] = total / visits
        self.explore[i] = self.bonus[i] / (1 + visits)
        self.total += 1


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
        """Actions of the environments' rows, as in their legal lists. The trees stay in
        roots until the next call."""
        self.original = env.original_actions()
        roots = [Tree(Node(*evaluated, self.c, self.fpu))
                 for evaluated in self.evaluate(env, rows)]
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
                        node.children[i] = Node(team, actions, priors, value, self.c,
                                                self.fpu)
                self.backup(tree, steps, values[k])
        self.roots = roots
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
        """The path to a child that does not exist yet: (node, child) pairs.

        Normalizing means to [0, 1] shifts all the scores of a node alike, which does not
        change the best: only the scale counts."""
        node, steps = tree.root, []
        span = tree.high - tree.low
        scale = 1.0 / span if span > 1e-9 else 0.0
        while True:
            explore = math.sqrt(node.total + 1) * node.explore
            i = int((node.means * scale + explore).argmax() if scale else explore.argmax())
            steps.append((node, i))
            child = node.children[i]
            if child is None:
                return steps[-1][0], steps
            node = child

    def backup(self, tree, steps, value):
        for node, i in steps:
            node.add(i, value)
        tree.seen(value)
