"""
World Model Encoder E_phi.

Table 2 spec:
  Encoder blocks layers:       [1, 1, 1, 1]
  Encoder blocks channels:     [32, 32, 32, 16]
  Encoder Downsampling layers: [1, 1, 0]   (per-stage downsample flags,
                                             stages 1-3 downsample, stage 4 does not)
  Encoder tanh clamp factor:   3

Input:  x in [0,1]^{64x64x3}
Output: z^0 in [-3,3]^{16x8x8}  (64 -> 32 -> 16 -> 8, 3 downsamples)

Appendix B: "changing the original RL encoder to downsample to
z_t in [-3,3]^{16x8x8}" is the only architectural encoder change vs. the
DIAMOND baseline's RL encoder.
"""
import torch
import torch.nn as nn

from .blocks import ResidualBlock, Downsample, latent_clamp
from ..config import EncoderConfig


class WorldModelEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.stem = nn.Conv2d(cfg.in_channels, cfg.block_channels[0], 3, padding=1)

        stages = []
        in_ch = cfg.block_channels[0]
        for layers, out_ch, do_down in zip(
            cfg.block_layers, cfg.block_channels, cfg.downsample_flags
        ):
            blocks = nn.ModuleList()
            for i in range(layers):
                blocks.append(ResidualBlock(in_ch, out_ch, cond_dim=None))
                in_ch = out_ch
            stage = nn.ModuleDict(
                {
                    "blocks": blocks,
                    "down": Downsample() if do_down else nn.Identity(),
                }
            )
            stages.append(stage)
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.tanh_clamp_factor = cfg.tanh_clamp_factor

    def forward(self, x: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """x: (B, 3, 64, 64) in [0,1]. Returns latent (B, 16, 8, 8)."""
        h = self.stem(x)
        for stage in self.stages:
            for block in stage["blocks"]:
                h = block(h)
            h = stage["down"](h)
        if clamp:
            h = latent_clamp(h, self.tanh_clamp_factor)
        return h

    def encode_sequence(self, x_seq: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """x_seq: (B, T, 3, 64, 64) -> (B, T, 16, 8, 8), batched over time."""
        b, t = x_seq.shape[:2]
        flat = x_seq.reshape(b * t, *x_seq.shape[2:])
        z = self.forward(flat, clamp=clamp)
        return z.reshape(b, t, *z.shape[1:])
