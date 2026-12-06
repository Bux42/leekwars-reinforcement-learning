"""Leek Wars reinforcement learning: Python side of the C environments."""

import os

# PyTorch's CPU threads (OpenMP) would otherwise spin while waiting for work, taking the CPU
# from the environments' threads: half of it, measured with costly classic AIs. Before torch.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from .builds import load_known_builds
from .vec import EPISODE_FIELDS, REWARD_PARTS, TRIMS, WAIT, VecEnv, action_table

__all__ = ["EPISODE_FIELDS", "REWARD_PARTS", "TRIMS", "WAIT", "VecEnv", "action_table",
           "load_known_builds"]
