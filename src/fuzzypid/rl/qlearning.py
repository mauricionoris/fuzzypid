from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class QLearningConfig:
    lr: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000


class TabularQLearner:
    def __init__(self, n_states: int, n_actions: int, cfg: QLearningConfig, seed: Optional[int] = None):
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float32)
        self._step = 0

    def epsilon(self) -> float:
        c = self.cfg
        if self._step >= c.epsilon_decay_steps:
            return float(c.epsilon_end)
        frac = self._step / float(c.epsilon_decay_steps)
        return float(c.epsilon_start + frac * (c.epsilon_end - c.epsilon_start))

    def select_action(self, state: int, eval_mode: bool = False) -> int:
        if eval_mode:
            return int(np.argmax(self.Q[state]))
        eps = self.epsilon()
        self._step += 1
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        c = self.cfg
        q_sa = self.Q[s, a]
        target = float(r)
        if not done:
            target += c.gamma * float(np.max(self.Q[s2]))
        self.Q[s, a] = q_sa + c.lr * (target - q_sa)
