from __future__ import annotations

from typing import Dict, List, Optional

import math


class FAMOBalancer:
    """Adaptive task-weight balancer for grouped multi-objective losses."""

    def __init__(
        self,
        n_tasks: int,
        temperature: float = 3.0,
        momentum: float = 0.7,
        warmup_epochs: int = 5,
        min_weight: float = 0.08,
    ) -> None:
        self.n_tasks = int(n_tasks)
        self.temperature = float(temperature)
        self.momentum = float(momentum)
        self.warmup_epochs = int(warmup_epochs)
        self.min_weight = float(min_weight)

        self.weights = [1.0 / self.n_tasks] * self.n_tasks
        self.prev_losses: Optional[List[float]] = None
        self.ema_ratios: Optional[List[float]] = None
        self.epoch_count = 0

    def get_weights(self) -> List[float]:
        """Return the current normalized task weights."""

        return list(self.weights)

    def step(self, current_losses: List[float]) -> None:
        """Update weights from smoothed loss ratios across epochs."""

        if len(current_losses) != self.n_tasks:
            raise ValueError(f'Expected {self.n_tasks} losses, got {len(current_losses)}')

        current = [max(float(value), 1e-12) for value in current_losses]
        self.epoch_count += 1
        if self.epoch_count <= self.warmup_epochs or self.prev_losses is None:
            self.weights = [1.0 / self.n_tasks] * self.n_tasks
            self.prev_losses = current
            return

        ratios = [
            curr / max(prev, 1e-12)
            for curr, prev in zip(current, self.prev_losses)
        ]
        if self.ema_ratios is None:
            self.ema_ratios = list(ratios)
        else:
            self.ema_ratios = [
                self.momentum * old + (1.0 - self.momentum) * new
                for old, new in zip(self.ema_ratios, ratios)
            ]

        logits = [ratio / max(self.temperature, 1e-6) for ratio in self.ema_ratios]
        max_logit = max(logits)
        exp_values = [math.exp(value - max_logit) for value in logits]
        total_exp = sum(exp_values)
        raw_weights = [value / total_exp for value in exp_values]

        clipped = [max(value, self.min_weight) for value in raw_weights]
        total = sum(clipped)
        self.weights = [value / total for value in clipped]
        self.prev_losses = current

    def get_weight_dict(self, task_names: List[str]) -> Dict[str, float]:
        """Expose weights with human-readable task names."""

        return {
            name: weight
            for name, weight in zip(task_names, self.weights)
        }

    def state_dict(self) -> Dict:
        """Serialize the balancer state for checkpointing."""

        return {
            'weights': self.weights,
            'prev_losses': self.prev_losses,
            'ema_ratios': self.ema_ratios,
            'epoch_count': self.epoch_count,
        }

    def load_state_dict(self, state: Dict) -> None:
        """Restore balancer state from a serialized checkpoint."""

        self.weights = list(state['weights'])
        self.prev_losses = state['prev_losses']
        self.ema_ratios = state['ema_ratios']
        self.epoch_count = int(state['epoch_count'])
