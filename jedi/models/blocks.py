"""
Shared convolutional building blocks.

Design note (ASSUMPTION): the paper specifies *what* conditions each model
(state via frame-stacking, action/time via "Adaptive Group Normalization")
and the per-stage channel/layer counts, but not the literal nn.Module
implementation. We use the standard, widely-used AdaGN residual block
formulation (GroupNorm -> per-channel scale+shift predicted from a
conditioning vector -> SiLU -> conv), which is the same primitive used by
EDM (Karras et al. 2022, cited as [42]) and by DIAMOND, the paper's stated
baseline codebase. This is a reconstruction, not a copy of any existing
repository (none is available), but it follows the mechanism named in the
paper exactly (Table 2: "Adaptive Group Normalization").
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int, max_groups: int = 32) -> int:
    for g in (max_groups, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class AdaGroupNorm(nn.Module):
    """GroupNorm with scale/shift predicted from a conditioning embedding."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels, affine=False)
        self.proj = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        scale = scale[:, :, None, None]
        shift = shift[:, :, None, None]
        return x * (1.0 + scale) + shift


class ResidualBlock(nn.Module):
    """Conv residual block, optionally AdaGN-conditioned.

    If cond_dim is None, falls back to a plain (unconditional) GroupNorm
    residual block -- used by the World Model Encoder, which Table 2 does
    not list as receiving any conditioning input.
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int = None):
        super().__init__()
        self.cond_dim = cond_dim
        if cond_dim is not None:
            self.norm1 = AdaGroupNorm(in_ch, cond_dim)
            self.norm2 = AdaGroupNorm(out_ch, cond_dim)
        else:
            self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
            self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        h = self.norm1(x, cond) if self.cond_dim is not None else self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h, cond) if self.cond_dim is not None else self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        return h + self.skip(x)


class Downsample(nn.Module):
    """Factor-2 spatial downsampling via max-pool, per paper caption of Table 2:
    'Downsampling layers refers to the Maxpool operation that downsamples the
    input height and width by a factor of 2.'"""

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


class FourierTimeEmbedding(nn.Module):
    """Sinusoidal/Fourier embedding of a scalar (used for c_noise in the
    denoiser). Standard EDM-style embedding (ASSUMPTION: exact embedding
    dim/frequencies not specified in the paper; we use a conventional
    random/log-linear Fourier feature embedding as in Karras et al. 2022)."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.register_buffer(
            "freqs", torch.randn(dim // 2) * 16.0, persistent=True
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) scalar noise-conditioning values (c_noise)
        args = t[:, None].float() * self.freqs[None, :] * 2 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ActionEmbedding(nn.Module):
    """Embeds a (possibly stacked) sequence of discrete actions into a
    single conditioning vector via a learned table + sum, then an MLP."""

    def __init__(self, num_actions: int, embed_dim: int, out_dim: int):
        super().__init__()
        self.embed = nn.Embedding(num_actions, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        # actions: (B, T) long tensor of past actions -> sum-pool over T
        e = self.embed(actions).sum(dim=1)
        return self.mlp(e)


class ContinuousActionEmbedding(nn.Module):
    """Embeds a sequence of continuous actions into a conditioning vector via an MLP."""

    def __init__(self, action_dim: int, embed_dim: int, out_dim: int):
        super().__init__()
        self.action_dim = action_dim
        self.mlp = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, out_dim),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        # actions: (B, T, action_dim) or (B, action_dim)
        if actions.ndim == 2:
            actions = actions.unsqueeze(1)
        b, t, d = actions.shape
        e = self.mlp(actions.reshape(b * t, d)).reshape(b, t, -1).mean(dim=1)
        return e


def latent_clamp(z: torch.Tensor, scale: float = 3.0) -> torch.Tensor:
    """C(z) = tanh(z / s) * s, s = 3 (section 3.2, Table 2 'tanh clamp
    factor'). Applied to both encoder outputs and denoiser outputs."""
    return torch.tanh(z / scale) * scale

