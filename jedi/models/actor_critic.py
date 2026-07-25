"""
Actor-Critic model (pi_omega, V_omega).

Table 2 spec ("Actor-Critic Model (πω and Vω)"):
  Encoder:       NIL   -> operates directly on the world-model latent z_t^0,
                           no separate CNN encoder (unlike DIAMOND, which
                           feeds raw pixels to its actor/critic -- this is
                           precisely the efficiency argument of section 5.2:
                           "JEDI instead gives the actor and critic a
                           learned latent z_t^0 ... rather than an
                           observation in R^{64x64x3}").
  LSTM dimension: 512

Section 3.2: "The policy is trained in an actor-critic framework. We
intentionally use REINFORCE so that the actor does not require
backpropagation through multi-step denoising."

ASSUMPTION: shared vs. separate LSTM for actor and critic is not specified.
We use two separate LSTMCells (one per head) fed the same flattened latent
input, since the paper lists a single "LSTM dimension" without indicating
weight sharing; separate recurrent state per head is the more conservative
(and DreamerV2/V3-consistent) choice, and keeps actor/critic optimization
fully decoupled as their separate optimizers (Table 3 weight decay row)
imply.
"""
import math
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from ..config import ActorCriticConfig


class ActorCritic(nn.Module):
    def __init__(self, cfg: ActorCriticConfig, latent_channels: int, latent_hw: int, is_continuous_action: bool = False):
        super().__init__()
        self.cfg = cfg
        self.is_continuous_action = is_continuous_action
        in_dim = latent_channels * latent_hw * latent_hw
        assert cfg.encoder == "none"  # Table 2: "NIL"

        self.in_proj_actor = nn.Linear(in_dim, cfg.lstm_dim)
        self.in_proj_critic = nn.Linear(in_dim, cfg.lstm_dim)
        self.actor_lstm = nn.LSTMCell(cfg.lstm_dim, cfg.lstm_dim)
        self.critic_lstm = nn.LSTMCell(cfg.lstm_dim, cfg.lstm_dim)

        if is_continuous_action:
            self.actor_mean_head = nn.Linear(cfg.lstm_dim, cfg.num_actions)
            self.actor_log_std_head = nn.Linear(cfg.lstm_dim, cfg.num_actions)
        else:
            self.actor_head = nn.Linear(cfg.lstm_dim, cfg.num_actions)
        self.critic_head = nn.Linear(cfg.lstm_dim, 1)

    def init_state(self, batch_size: int, device):
        za = torch.zeros(batch_size, self.cfg.lstm_dim, device=device)
        zc = torch.zeros(batch_size, self.cfg.lstm_dim, device=device)
        return (za, za.clone()), (zc, zc.clone())

    def _flatten(self, z0: torch.Tensor) -> torch.Tensor:
        return z0.flatten(1)

    def actor_step(self, z0, actor_state):
        x = torch.nn.functional.silu(self.in_proj_actor(self._flatten(z0)))
        h, c = self.actor_lstm(x, actor_state)
        if self.is_continuous_action:
            mean = self.actor_mean_head(h)
            log_std = self.actor_log_std_head(h).clamp(-5, 2)
            return (mean, log_std), (h, c)
        else:
            logits = self.actor_head(h)
            return logits, (h, c)

    def critic_step(self, z0, critic_state):
        x = torch.nn.functional.silu(self.in_proj_critic(self._flatten(z0)))
        h, c = self.critic_lstm(x, critic_state)
        value = self.critic_head(h).squeeze(-1)
        return value, (h, c)

    def act(self, z0, actor_state, sample: bool = True):
        step_out, actor_state = self.actor_step(z0, actor_state)
        if self.is_continuous_action:
            mean, log_std = step_out
            std = log_std.exp()
            dist = Normal(mean, std)
            if sample:
                u = dist.rsample()
            else:
                u = mean
            action = torch.tanh(u)
            # Jacobian correction for tanh squashing
            log_prob = (dist.log_prob(u) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            return action, log_prob, entropy, actor_state
        else:
            logits = step_out
            dist = Categorical(logits=logits)
            action = dist.sample() if sample else torch.argmax(logits, dim=-1)
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return action, log_prob, entropy, actor_state

