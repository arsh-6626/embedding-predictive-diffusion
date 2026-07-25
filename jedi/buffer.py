"""
Replay buffer D storing (x_t, a_t, r_t, d_t) transitions and supporting the
sequence sampling required by Algorithm 1's UPDATE_* procedures:
  - UPDATE_LATENT_DIFFUSION_MODEL needs (x_{t-L+1..t+1}, a_{t-L+1..t})
  - UPDATE_REWARD_END_MODEL   needs (x_i, a_i, r_i, d_i) for i in a
                                burn-in+horizon window of length BR+H
  - UPDATE_ACTOR_CRITIC        needs an initial burn-in buffer of L frames

SIMPLIFICATION: this is a plain in-memory ring buffer over frame-level
transitions (contiguous episodes concatenated with episode-boundary
tracking), not the exact DIAMOND storage engine (which uses a segment/
memory-mapped dataset for large-scale Atari100k runs). Functionally
equivalent for the purpose of this implementation; swap in a disk-backed
store for full-scale runs.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch


@dataclass
class Transition:
    obs: np.ndarray      # (3, 64, 64) uint8
    action: int
    reward: float        # already clipped to {-1, 0, 1}
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape=(3, 64, 64), action_shape=(), is_continuous_action=False):
        self.capacity = capacity
        self.is_continuous_action = is_continuous_action
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        act_dtype = np.float32 if is_continuous_action else np.int64
        self.action = np.zeros((capacity, *action_shape), dtype=act_dtype)
        self.reward = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.bool_)
        self.episode_start = np.zeros((capacity,), dtype=np.bool_)
        self.size = 0
        self.ptr = 0

    def add(self, obs: np.ndarray, action, reward: float, done: bool, ep_start: bool):
        i = self.ptr
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.done[i] = done
        self.episode_start[i] = ep_start
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _valid_start_indices(self, seq_len: int) -> np.ndarray:
        """Indices t such that [t, t+seq_len) lies within a single episode
        and within currently-filled buffer range."""
        valid = []
        n = self.size
        for t in range(n - seq_len):
            window_starts = self.episode_start[t + 1 : t + seq_len]
            if not window_starts.any():
                valid.append(t)
        return np.array(valid, dtype=np.int64)

    def sample_sequences(
        self, batch_size: int, seq_len: int, device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns obs (B,T,3,64,64) float32 in [0,1], actions (B,T,...) float32 or long,
        rewards (B,T) float32, dones (B,T) float32."""
        valid = self._valid_start_indices(seq_len)
        if len(valid) == 0:
            raise RuntimeError("Not enough data in buffer for requested seq_len.")
        starts = np.random.choice(valid, size=batch_size, replace=True)

        obs = np.stack([self.obs[s : s + seq_len] for s in starts])
        act = np.stack([self.action[s : s + seq_len] for s in starts])
        rew = np.stack([self.reward[s : s + seq_len] for s in starts])
        done = np.stack([self.done[s : s + seq_len] for s in starts])

        obs_t = torch.from_numpy(obs).float().to(device) / 255.0
        act_t = torch.from_numpy(act).float().to(device) if self.is_continuous_action else torch.from_numpy(act).long().to(device)
        rew_t = torch.from_numpy(rew).float().to(device)
        done_t = torch.from_numpy(done).float().to(device)
        return obs_t, act_t, rew_t, done_t
