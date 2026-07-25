"""
Reverse-diffusion sampler S used at inference time (Fig. 1b, Algorithm 1
line: "Sample next observation z_{i+1}^0 by simulating reverse diffusion
process with D_theta").

Table 3 spec:
  Diffusion Sampling Method: Euler
  Number of steps:           3
  S churn:                   1 (only for stochastic experiments)

ASSUMPTION: the Karras et al. 2022 sigma schedule
  sigma_i = (sigma_max^(1/rho) + i/(N-1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho
is used, with (sigma_min, sigma_max, rho) as documented in config.py
(not given explicitly in the paper). The deterministic Euler ODE step
follows Algorithm 1 of Karras et al. 2022; the stochastic variant (used
only for the random-frameskip experiments, per Table 3's S_churn note)
adds the churn/noise-injection step from the same paper. Neither the
exact stochastic-sampler formula nor S_noise/S_min/S_max are given in the
paper, so for the stochastic branch we use Karras et al.'s reference
formula with S_tmin=0, S_tmax=inf, S_noise=1 (i.e. churn applied at every
step), which is the simplest reading consistent with "S churn: 1".
"""
import torch

from .models.diffusion import LatentDenoiser
from .config import DiffusionSamplingConfig


def make_sigma_schedule(cfg: DiffusionSamplingConfig, device) -> torch.Tensor:
    n = cfg.num_steps
    rho = cfg.rho
    i = torch.arange(n, device=device, dtype=torch.float64)
    max_inv_rho = cfg.sigma_max ** (1 / rho)
    min_inv_rho = cfg.sigma_min ** (1 / rho)
    sigmas = (max_inv_rho + i / max(n - 1, 1) * (min_inv_rho - max_inv_rho)) ** rho
    sigmas = torch.cat([sigmas, torch.zeros(1, device=device, dtype=torch.float64)])
    return sigmas.float()


@torch.no_grad()
def sample_next_latent(
    denoiser: LatentDenoiser,
    z_past: torch.Tensor,     # (B, L, C, H, W)
    a_past: torch.Tensor,     # (B, L)
    cfg: DiffusionSamplingConfig,
    stochastic: bool = False,
    generator: torch.Generator = None,
) -> torch.Tensor:
    """Starts from pure noise and denoises to z_{t+1}^0 via `cfg.num_steps`
    Euler steps, following Fig. 1(b)."""
    device = z_past.device
    b, l, c, h, w = z_past.shape
    sigmas = make_sigma_schedule(cfg, device)

    z = torch.randn(b, c, h, w, device=device, generator=generator) * sigmas[0]

    for i in range(cfg.num_steps):
        sigma_cur = sigmas[i].expand(b)
        sigma_next = sigmas[i + 1].expand(b)

        if stochastic and cfg.s_churn > 0:
            # Karras et al. 2022 stochastic churn step.
            gamma = min(cfg.s_churn / cfg.num_steps, 2**0.5 - 1)
            sigma_hat = sigma_cur * (1 + gamma)
            noise = torch.randn(b, c, h, w, device=device, generator=generator)
            z = z + noise * torch.sqrt(
                torch.clamp(sigma_hat**2 - sigma_cur**2, min=0.0)
            ).view(b, 1, 1, 1)
            sigma_cur = sigma_hat

        d_pred = denoiser(z, sigma_cur, z_past, a_past)  # predicts clean latent
        # Convert clean-latent prediction into the ODE derivative dz/dsigma.
        derivative = (z - d_pred) / sigma_cur.clamp(min=1e-8).view(b, 1, 1, 1)
        dt = (sigma_next - sigma_cur).view(b, 1, 1, 1)
        z = z + derivative * dt

    return z  # z_{t+1}^0 (approx clean latent, sigma_next=0 at final step)
