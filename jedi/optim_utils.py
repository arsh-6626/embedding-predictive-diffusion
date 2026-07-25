"""Linear warm-up LR scheduling, per Table 3's per-module warm-up step
counts (Dθ: 1e3, Rψ: 1e2, actor-critic: 1e2)."""
import torch


class LinearWarmup:
    def __init__(self, optimizer: torch.optim.Optimizer, base_lr: float, warmup_steps: int):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = max(warmup_steps, 1)
        self.step_count = 0

    def step(self):
        self.step_count += 1
        scale = min(1.0, self.step_count / self.warmup_steps)
        for group in self.optimizer.param_groups:
            group["lr"] = group.get("_base_lr", self.base_lr) * scale


def make_adamw(param_groups, eps: float, weight_decay: float):
    return torch.optim.AdamW(param_groups, eps=eps, weight_decay=weight_decay)
