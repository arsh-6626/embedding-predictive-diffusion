"""
Reward/Termination Model R_psi.

Table 2 spec ("Reward/Termination Model (Rψ)"):
  Action conditioning mechanism:      Adaptive Group Normalization
  Residual blocks layers:             [2, 2, 2, 2]
  Residual blocks channels:           [32, 32, 32, 32]
  Encoder Downsampling layers:        NIL (no spatial downsampling)
  Residual blocks conditioning dim:   128
  LSTM dimension:                     512

Eq. (9):  loss = sum_t CE(R_psi(z_t^0), (r_t, d_t))
Algorithm 1 (UPDATE_REWARD_END_MODEL): recurrent over a burn-in + sequence
window using an LSTM with hidden/cell state (h, c), reset to zero at the
start of each sampled sub-trajectory.

Reward target is CE against sign(r_t) in {-1, 0, 1} per reward clipping
{-1, 0, 1} (Table 3, Environment: "Reward clipping"), giving 3 reward
classes (Table 2: "#Reward classes" not listed explicitly by that name but
Table 3 reward-clip range fixes it to 3 -- documented as ASSUMPTION-by-
consequence, not invention).
Termination is a binary CE (episode end flag).
"""
import torch
import torch.nn as nn

from .blocks import ResidualBlock, ActionEmbedding, ContinuousActionEmbedding
from ..config import RewardEndConfig


class RewardEndModel(nn.Module):
    def __init__(self, cfg: RewardEndConfig, num_actions: int, latent_channels: int, is_continuous_action: bool = False):
        super().__init__()
        self.cfg = cfg
        (hidden_ch,) = set(cfg.res_block_channels[:1])  # all stages share 32 per Table 2

        if is_continuous_action:
            self.action_embed = ContinuousActionEmbedding(
                action_dim=num_actions, embed_dim=64, out_dim=cfg.cond_dim
            )
        else:
            self.action_embed = ActionEmbedding(
                num_actions=num_actions, embed_dim=64, out_dim=cfg.cond_dim
            )
        self.stem = nn.Conv2d(latent_channels, cfg.res_block_channels[0], 3, padding=1)

        stages = []
        in_ch = cfg.res_block_channels[0]
        for layers, out_ch in zip(cfg.res_block_layers, cfg.res_block_channels):
            blocks = nn.ModuleList(
                [
                    ResidualBlock(in_ch if i == 0 else out_ch, out_ch, cond_dim=cfg.cond_dim)
                    for i in range(layers)
                ]
            )
            stages.append(blocks)
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        # cfg.downsampling is False ("NIL") -> spatial size stays 8x8 throughout.
        assert not cfg.downsampling

        self.pool = nn.AdaptiveAvgPool2d(1)
        conv_feat_dim = cfg.res_block_channels[-1]

        self.pre_lstm = nn.Linear(conv_feat_dim, cfg.lstm_dim)
        self.lstm = nn.LSTMCell(cfg.lstm_dim, cfg.lstm_dim)

        self.reward_head = nn.Linear(cfg.lstm_dim, cfg.num_reward_classes)
        self.term_head = nn.Linear(cfg.lstm_dim, 1)

    def init_state(self, batch_size: int, device):
        h = torch.zeros(batch_size, self.cfg.lstm_dim, device=device)
        c = torch.zeros(batch_size, self.cfg.lstm_dim, device=device)
        return h, c

    def step(self, z0: torch.Tensor, action: torch.Tensor, h, c):
        """Single-timestep forward.
        z0: (B, C, H, W) clean latent
        action: (B,) current action a_i
        h, c: LSTM hidden/cell states
        Returns (reward_logits, term_logit, (h', c')).
        """
        cond = self.action_embed(action.unsqueeze(1))
        feat = self.stem(z0)
        for blocks in self.stages:
            for block in blocks:
                feat = block(feat, cond)
        feat = self.pool(feat).flatten(1)
        lstm_in = torch.nn.functional.silu(self.pre_lstm(feat))
        h, c = self.lstm(lstm_in, (h, c))
        reward_logits = self.reward_head(h)
        term_logit = self.term_head(h).squeeze(-1)
        return reward_logits, term_logit, (h, c)

    def forward_sequence(self, z0_seq: torch.Tensor, action_seq: torch.Tensor):
        """z0_seq: (B, T, C, H, W); action_seq: (B, T)
        Returns reward_logits (B,T,3), term_logits (B,T)."""
        b, t = z0_seq.shape[:2]
        h, c = self.init_state(b, z0_seq.device)
        rewards, terms = [], []
        for i in range(t):
            r_logits, d_logit, (h, c) = self.step(z0_seq[:, i], action_seq[:, i], h, c)
            rewards.append(r_logits)
            terms.append(d_logit)
        return torch.stack(rewards, dim=1), torch.stack(terms, dim=1)
