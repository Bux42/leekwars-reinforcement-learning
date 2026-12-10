"""PPO on self-play rollouts.

Each environment interleaves the decisions of both teams. Each team of each fight is its
own trajectory: the reward and the next value of a decision come from the team's next
decision, or from the end of the fight.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .model import Inputs, Legal, gather


def advantages(team, first, done, rewards, end_rewards, values, last, gamma, lam):
    """Generalized advantage estimation for interleaved trajectories.

    Arrays of shape (steps, envs): at each decision, the deciding team, whether it is its
    first one in the fight, whether a fight ended just before, the reward of the team's
    previous decision, and the value. end_rewards is (steps, envs, 2). last holds the same
    for the decision following the rollout, as a tuple.

    Returns advantages, and whether they are valid: the last decision of a team in the
    rollout is not, when its outcome is still unknown.
    """
    steps, envs = team.shape
    index = np.arange(envs)
    known = np.zeros((envs, 2), bool)
    reward = np.zeros((envs, 2), np.float32)
    next_value = np.zeros((envs, 2), np.float32)
    next_advantage = np.zeros((envs, 2), np.float32)
    alive = np.zeros((envs, 2), np.float32)

    def precede(team, first, done, received, ended, value, advantage):
        """Prepare what earlier decisions will see."""
        team = team.astype(np.intp)
        known[index, team] = first == 0
        reward[index, team] = received
        next_value[index, team] = value
        next_advantage[index, team] = advantage
        alive[index, team] = 1
        over = done != 0
        known[over] = True
        reward[over] = ended[over]
        next_value[over] = 0
        next_advantage[over] = 0
        alive[over] = 0

    precede(*last, np.zeros(envs, np.float32))
    result = np.zeros((steps, envs), np.float32)
    valid = np.zeros((steps, envs), bool)
    for t in range(steps - 1, -1, -1):
        k = team[t].astype(np.intp)
        usable = known[index, k]
        delta = (reward[index, k] + gamma * alive[index, k] * next_value[index, k]
                 - values[t])
        current = np.where(
            usable, delta + gamma * lam * alive[index, k] * next_advantage[index, k], 0)
        result[t] = current
        valid[t] = usable
        precede(team[t], first[t], done[t], rewards[t], end_rewards[t], values[t], current)
    return result, valid


class Rollout:
    """Decisions of one rollout. What the network needs stays on its device, the rest in
    arrays of shape (steps, envs, ...). Lists of varying lengths are kept one after the
    other, with their sizes on the CPU."""

    def __init__(self, env, steps, device="cpu", targets=False):
        """targets: also keep improved policies of some decisions (see save_targets)."""
        n = env.envs
        self.steps, self.envs = steps, n
        self.device = torch.device(device)
        self.floats = torch.zeros((steps, n, env.float_count), device=device)
        self.place = torch.zeros((steps, n), dtype=torch.long, device=device)
        # Each action is kept as its position in the list of legal ones.
        self.choices = torch.zeros((steps, n), dtype=torch.long, device=device)
        self.log_probs = torch.zeros((steps, n), device=device)
        self.estimates = torch.zeros((steps, n), device=device)
        names = ("legal", "held") + (("sight",) if env.sight is not None else ())
        self.lists = {name: [None] * steps for name in names}
        self.sizes = {name: torch.zeros((steps, n), dtype=torch.long) for name in names}
        self.team = np.zeros((steps, n), np.uint8)
        self.first = np.zeros((steps, n), np.uint8)
        self.done = np.zeros((steps, n), np.uint8)
        self.rewards = np.zeros((steps, n), np.float32)
        self.end_rewards = np.zeros((steps, n, 2), np.float32)
        self.trained = np.ones((steps, n), bool)
        if targets:
            self.lists["target"] = [None] * steps
            self.sizes["target"] = torch.zeros((steps, n), dtype=torch.long)
            self.looked = np.zeros((steps, n), bool)
        self.values = self.advantages = self.returns = self.valid = None

    def save(self, t, env):
        """Keep the pending decisions, and return the inputs of the network."""
        self.floats[t].copy_(torch.from_numpy(env.floats), non_blocking=True)
        self.place[t] = torch.from_numpy(env.place.astype(np.int64)).to(self.device)
        for name in self.lists:
            if name == "target":
                continue
            values = env.legal_actions if name == "legal" else getattr(env, name)
            sizes = getattr(env, name + "_counts")
            # A copy, even on the CPU: the environment writes there again.
            self.lists[name][t] = torch.from_numpy(values).to(self.device, non_blocking=True,
                                                              copy=True)
            self.sizes[name][t] = torch.from_numpy(sizes)
        if "target" in self.lists:
            self.lists["target"][t] = torch.zeros(len(env.legal_actions), device=self.device)
            self.sizes["target"][t] = self.sizes["legal"][t]
            self.looked[t] = False
        for name in ("team", "first", "done"):
            getattr(self, name)[t] = getattr(env, name)
        self.rewards[t] = env.rewards.sum(1)
        self.end_rewards[t] = env.end_rewards.sum(2)
        sight = "sight" in self.lists
        return Inputs(self.floats[t], self.place[t], self.lists["held"][t],
                      self.sizes["held"][t],
                      Legal(self.lists["legal"][t], self.sizes["legal"][t]),
                      sight=self.lists["sight"][t] if sight else None,
                      sight_sizes=self.sizes["sight"][t] if sight else None)

    def save_targets(self, t, rows, values):
        """Improved policies of some rows of decision t (see search.Lookahead): values over
        the legal actions of every row, as env.legal_actions holds them, zeros elsewhere."""
        self.lists["target"][t] = torch.from_numpy(values.astype(np.float32)).to(self.device)
        self.looked[t, rows] = True

    def finish(self, env, last_value, gamma, lam):
        last = (env.team, env.first, env.done, env.rewards.sum(1), env.end_rewards.sum(2),
                last_value)
        self.values = self.estimates.cpu().numpy()
        self.advantages, self.valid = advantages(
            self.team, self.first, self.done, self.rewards, self.end_rewards, self.values,
            last, gamma, lam)
        self.valid &= self.trained
        self.returns = self.advantages + self.values

    def pick(self, picked):
        """Inputs of some decisions, given by their positions in a flattened rollout."""
        device = self.device
        there = picked.to(device, non_blocking=True)
        lists = {}
        for name in self.lists:
            sizes = self.sizes[name].flatten()
            chosen = sizes[picked]
            lists[name] = (*gather(*self._flat[name], there, chosen), chosen)
        actions, rows, sizes = lists["legal"]
        held, held_rows, held_sizes = lists["held"]
        sight, _, sight_sizes = lists.get("sight", (None, None, None))
        inputs = Inputs(self.floats.flatten(0, 1)[there], self.place.flatten()[there], held,
                        held_sizes, Legal(actions, sizes, rows), held_rows, sight,
                        sight_sizes)
        if "target" in lists:
            # Aligned with the legal actions: the same sizes, in the same order.
            inputs.target = lists["target"][0]
        return inputs, there

    def minibatches(self, size, generator, keep=1.0):
        """Shuffled minibatches of the decisions to learn from: inputs, and the rest. With
        keep below 1, only that share of them: those whose advantage is the farthest from
        the mean, as normalized advantages rank them."""
        chosen = np.flatnonzero(self.valid.reshape(-1))
        if keep < 1 and len(chosen) > 1:
            advantages = self.advantages.reshape(-1)[chosen]
            count = max(1, int(round(keep * len(chosen))))
            farthest = np.argpartition(-np.abs(advantages - advantages.mean()), count - 1)
            chosen = np.sort(chosen[farthest[:count]])
        if "target" in self.lists:
            # Decisions with an improved policy are always learned from.
            chosen = np.union1d(chosen, np.flatnonzero((self.valid & self.looked).reshape(-1)))
        self.kept = len(chosen)
        chosen = torch.from_numpy(chosen)
        order = torch.randperm(len(chosen), generator=generator)
        self._flat = {}
        for name, lists in self.lists.items():
            sizes = self.sizes[name].flatten()
            self._flat[name] = (torch.cat(lists), (sizes.cumsum(0) - sizes).to(self.device),
                                sizes.to(self.device))
        flat = {name: getattr(self, name).flatten() for name in ("choices", "log_probs")}
        for name in ("advantages", "returns"):
            flat[name] = torch.from_numpy(getattr(self, name).reshape(-1)).to(self.device)
        if "target" in self.lists:
            flat["looked"] = torch.from_numpy(self.looked.reshape(-1)).to(self.device)
        for start in range(0, len(chosen), size):
            # Reading memory in order is faster.
            picked = chosen[order[start:start + size]].sort().values
            inputs, there = self.pick(picked)
            yield inputs, {name: tensor[there] for name, tensor in flat.items()}


def hl_gauss_loss(logits, targets, support):
    """Cross-entropy of a value's distribution over evenly spread values (support) against
    each target spread as a Gaussian of 0.75 bin width over the bins (HL-Gauss, Farebrother
    et al. 2024, "Stop Regressing")."""
    width = support[1] - support[0]
    edges = torch.cat([support - width / 2, support[-1:] + width / 2])
    sigma = 0.75 * width
    targets = targets.clamp(float(support[0]), float(support[-1]))
    cdf = 0.5 * (1 + torch.special.erf((edges[None, :] - targets[:, None]) / (sigma * 2 ** 0.5)))
    probs = cdf[:, 1:] - cdf[:, :-1]
    probs = probs / probs.sum(1, keepdim=True).clamp(min=1e-8)
    return -(probs * torch.log_softmax(logits.float(), 1)).sum(1).mean()


@dataclass
class Update:
    """Averages over the minibatches of an update."""
    policy_loss: float = 0
    value_loss: float = 0
    entropy: float = 0
    approx_kl: float = 0
    clip_fraction: float = 0
    grad_norm: float = 0
    explained_variance: float = 0
    epochs: int = 0
    samples: int = 0
    kept: int = 0                  # decisions learned from, see Rollout.minibatches
    distill: float = 0             # cross-entropy to the improved policies, where there are


def update(model, optimizer, rollout, config, generator):
    device = rollout.device
    names = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
             "grad_norm", "distill")
    look_weight = getattr(config, "look_weight", 0.0)
    # Kept on the device: reading each value would wait for the GPU.
    totals = torch.zeros(len(names), device=device)
    count = epochs = 0
    for _ in range(config.epochs):
        before = totals.clone()
        batches = 0
        for inputs, batch in rollout.minibatches(config.minibatch, generator,
                                                 getattr(config, "keep", 1.0)):
            distribution, value, bins = model(inputs, value_logits=True)
            log_prob = distribution.log_probs[inputs.legal.offsets + batch["choices"]]
            log_ratio = log_prob - batch["log_probs"]
            ratio = log_ratio.exp()
            advantage = batch["advantages"]
            if len(advantage) > 1:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            if bins is None:
                value_loss = 0.5 * (value - batch["returns"]).pow(2).mean()
            else:
                value_loss = hl_gauss_loss(bins, batch["returns"], model.value_support)
            entropy = distribution.entropy().mean()
            loss = (policy_loss + config.value_weight * value_loss
                    - config.entropy_weight * entropy)
            distill = torch.zeros((), device=device)
            if "looked" in batch:
                # Toward the improved policies of the decisions that have one.
                looked = batch["looked"]
                cross = -(inputs.target * distribution.log_probs)
                per_row = torch.zeros(len(looked), device=device).index_add(
                    0, inputs.legal.rows, cross)
                distill = (per_row * looked).sum() / looked.sum().clamp(min=1)
                loss = loss + look_weight * distill
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                totals += torch.stack([
                    policy_loss, value_loss, entropy, ((ratio - 1) - log_ratio).mean(),
                    ((ratio - 1).abs() > config.clip).float().mean(), norm, distill])
            batches += 1
            count += 1
        epochs += 1
        seen = totals - before
        if batches and not torch.isfinite(seen).all():
            raise FloatingPointError("the loss or the gradient is not finite")
        if config.target_kl and batches and seen[3].item() / batches > config.target_kl:
            break
    totals = dict(zip(names, totals.tolist()))
    returns = rollout.returns[rollout.valid]
    values = rollout.values[rollout.valid]
    variance = returns.var() if len(returns) else 0
    explained = float(1 - (returns - values).var() / variance) if variance > 0 else 0.0
    return Update(**{name: total / max(count, 1) for name, total in totals.items()},
                  explained_variance=explained, epochs=epochs, samples=len(returns),
                  kept=getattr(rollout, "kept", len(returns)))
