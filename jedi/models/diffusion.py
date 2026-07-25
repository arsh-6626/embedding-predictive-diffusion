"""
Latent Diffusion Dynamics Model D_theta (EDM-preconditioned denoiser).

Table 2 spec ("Latent Diffusion Dynamics Model (Dθ)"):
  State conditioning mechanism:   frame stacking
  Action conditioning mechanism:  Adaptive Group Normalization
  Diffusion time conditioning:    Adaptive Group Normalization
  Residual blocks layers:         [1]
  Residual blocks channels:       [160]
  UNET Downsampling:              NIL  (no spatial downsampling)
  Residual blocks cond. dim:      256
  Sigma data:                     1

Eq. (7):  D_theta(z_t+1^tau, Z_t^tau) = c_skip*z_t+1^tau
                                          + c_out * F_theta(c_in*z_t+1^tau, Z_t^tau)
with Z_t^tau := (c_noise^tau, z^0_{t-3:t}, a_{t-3:t})  (conditioning tuple).

ASSUMPTION (architecture realization of "frame stacking" for the state
conditioning): the past L=4 clean latents z^0_{t-3:t} are concatenated
channel-wise with the noisy target latent z_t+1^tau and fed as the spatial
input to F_theta (this is the standard "frame-stacking" conditioning used
by DIAMOND for its pixel-space denoiser, transplanted to latent space, per
the paper's explicit statement in Appendix B that JEDI is the DIAMOND
pixel-diffusion codebase with encoder/UNet dimensionality changes only).
Actions and the diffusion time embedding are combined into a single
256-dim conditioning vector and injected via AdaGN at every residual block,
exactly as named in Table 2.

ASSUMPTION: EDM preconditioning coefficients (c_skip, c_out, c_in, c_noise)
follow the closed-form expressions of Karras et al. 2022 [42], which the
paper cites directly for "the standard EDM preconditioning coefficients"
(section 3.1, just below Eq. 7). These are not re-derived in the paper, so
we use the published EDM formulas verbatim.
"""
import torch
import torch.nn as nn

from .blocks import ResidualBlock, FourierTimeEmbedding, ActionEmbedding, ContinuousActionEmbedding
from ..config import DenoiserConfig


class DenoiserBackbone(nn.Module):
    """F_theta: takes the (preconditioned) noisy latent concatenated with
    past latents, plus a conditioning vector (time+action), returns the
    same-shape output used to build D_theta via Eq. (7)."""

    def __init__(self, cfg: DenoiserConfig):
        super().__init__()
        in_ch = cfg.latent_channels * (1 + cfg.num_cond_frames)  # target + L past
        (hidden_ch,) = cfg.res_block_channels  # Table 2: [160], single stage
        (num_layers,) = cfg.res_block_layers  # Table 2: [1]

        self.stem = nn.Conv2d(in_ch, hidden_ch, 3, padding=1)
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(hidden_ch, hidden_ch, cond_dim=cfg.cond_dim)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.GroupNorm(
            num_groups=min(32, hidden_ch), num_channels=hidden_ch
        )
        self.out_conv = nn.Conv2d(hidden_ch, cfg.latent_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        # unet_downsampling is False per Table 2 ("NIL"): the backbone stays
        # at the native 8x8 latent resolution throughout, no U-Net skip
        # pyramid is used, consistent with "modifying the diffusion UNET
        # into a single layer without downsampling" (Appendix B).
        assert not cfg.unet_downsampling

    def forward(self, x_in: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_in)
        for block in self.blocks:
            h = block(h, cond)
        h = torch.nn.functional.silu(self.out_norm(h))
        return self.out_conv(h)


class LatentDenoiser(nn.Module):
    """EDM-preconditioned wrapper implementing D_theta of Eq. (7)."""

    def __init__(self, cfg: DenoiserConfig, num_actions: int, is_continuous_action: bool = False):
        super().__init__()
        self.cfg = cfg
        self.sigma_data = cfg.sigma_data

        # ASSUMPTION: time-embedding dim and action-embedding dim are not
        # specified; we split the 256-dim cond_dim evenly and project both
        # to the full cond_dim before summation (standard practice).
        time_dim = cfg.cond_dim
        self.time_embed = nn.Sequential(
            FourierTimeEmbedding(time_dim),
            nn.Linear(time_dim, cfg.cond_dim),
            nn.SiLU(),
            nn.Linear(cfg.cond_dim, cfg.cond_dim),
        )
        if is_continuous_action:
            self.action_embed = ContinuousActionEmbedding(
                action_dim=num_actions, embed_dim=64, out_dim=cfg.cond_dim
            )
        else:
            self.action_embed = ActionEmbedding(
                num_actions=num_actions, embed_dim=64, out_dim=cfg.cond_dim
            )
        self.backbone = DenoiserBackbone(cfg)

    # ---- EDM preconditioning coefficients (Karras et al. 2022) ----
    def _c_skip(self, sigma):
        return self.sigma_data**2 / (sigma**2 + self.sigma_data**2)

    def _c_out(self, sigma):
        return sigma * self.sigma_data / torch.sqrt(sigma**2 + self.sigma_data**2)

    def _c_in(self, sigma):
        return 1.0 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def _c_noise(self, sigma):
        return 0.25 * torch.log(sigma)

    def forward(
        self,
        z_noisy: torch.Tensor,       # (B, C, H, W)  z_{t+1}^tau
        sigma: torch.Tensor,         # (B,)          tau (== sigma, identity schedule per Table 3)
        z_past: torch.Tensor,        # (B, L, C, H, W) z^0_{t-3:t}
        a_past: torch.Tensor,        # (B, L) past actions
    ) -> torch.Tensor:
        """Returns D_theta(z_t+1^tau, Z_t^tau), the EDM-preconditioned
        prediction of the clean latent z_t+1^0."""
        b = z_noisy.shape[0]
        sigma = sigma.view(b, 1, 1, 1)

        c_skip = self._c_skip(sigma)
        c_out = self._c_out(sigma)
        c_in = self._c_in(sigma)
        c_noise = self._c_noise(sigma.view(b))

        cond = self.time_embed(c_noise) + self.action_embed(a_past)

        z_past_flat = z_past.reshape(b, -1, z_past.shape[-2], z_past.shape[-1])
        net_in = torch.cat([c_in * z_noisy, z_past_flat], dim=1)

        f_out = self.backbone(net_in, cond)
        d_out = c_skip * z_noisy + c_out * f_out
        return d_out

    def raw_network_output(
        self,
        z_noisy: torch.Tensor,
        sigma: torch.Tensor,
        z_past: torch.Tensor,
        a_past: torch.Tensor,
    ) -> torch.Tensor:
        """Returns F_theta(c_in * z_noisy, Z_t^tau) directly, i.e. the raw
        network output used on the LHS of the training loss in Eq. (8),
        without recombining with c_skip/c_out. Used by losses.py."""
        b = z_noisy.shape[0]
        sigma_v = sigma.view(b, 1, 1, 1)
        c_in = self._c_in(sigma_v)
        c_noise = self._c_noise(sigma_v.view(b))
        cond = self.time_embed(c_noise) + self.action_embed(a_past)
        z_past_flat = z_past.reshape(b, -1, z_past.shape[-2], z_past.shape[-1])
        net_in = torch.cat([c_in * z_noisy, z_past_flat], dim=1)
        return self.backbone(net_in, cond)

    def precond_coeffs(self, sigma: torch.Tensor):
        b = sigma.shape[0]
        sigma_v = sigma.view(b, 1, 1, 1)
        return self._c_skip(sigma_v), self._c_out(sigma_v), self._c_in(sigma_v)
