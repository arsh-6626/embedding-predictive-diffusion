"""
Loss functions implementing Eq. (8), Eq. (9), and the REINFORCE +
lambda-return actor-critic objective of section 3.2 / Algorithm 1.
"""
from typing import Tuple
import torch
import torch.nn.functional as F

from .config import DiffusionSamplingConfig, RLConfig
from .models.diffusion import LatentDenoiser
from .models.blocks import latent_clamp


def sample_log_normal_sigma(
    batch_size: int, cfg: DiffusionSamplingConfig, device
) -> torch.Tensor:
    """log(sigma) ~ N(P_mean, P_std^2); tau := sigma (Algorithm 1: 'Define
    tau := sigma  # default identity schedule from EDM')."""
    log_sigma = torch.randn(batch_size, device=device) * cfg.p_std + cfg.p_mean
    return log_sigma.exp()


def joint_embedding_diffusion_loss(
    denoiser: LatentDenoiser,
    z0_past: torch.Tensor,       # (B, L, C, H, W) clean past latents (grad-enabled, from encoder)
    a_past: torch.Tensor,        # (B, L)
    z0_target: torch.Tensor,     # (B, C, H, W) clean *target* latent (from encoder, NOT yet stop-gradded)
    sampling_cfg: DiffusionSamplingConfig,
    stop_grad_target: bool = True,
) -> torch.Tensor:
    """Eq. (8):

        E_{z,x,tau} || F_theta(c_in * sg(z_{t+1}^tau), Z_t^tau)
                        - (1/c_out) * (sg(z_{t+1}^0) - c_skip * sg(z_{t+1}^tau)) ||^2

    Note from Eq. (8) and Algorithm 1 line 31 ("derive z0_{t+1} = sg(z0_{t+1})
    # detach gradients from the target latent"): stop-gradient is applied to
    the *target* latent z_{t+1}^0 (and, per Eq. 8's sg() on both z_{t+1}^tau
    terms, to the noised sample as well) -- but gradients DO flow into the
    encoder through z0_past (the conditioning context), which is how the
    encoder is trained end-to-end by this objective (main text: "Crucially,
    gradients from both losses update the encoder directly through z_t^0").
    """
    b = z0_target.shape[0]
    sigma = sample_log_normal_sigma(b, sampling_cfg, z0_target.device)

    z0_target_sg = z0_target.detach() if stop_grad_target else z0_target
    noise = torch.randn_like(z0_target_sg)
    z_tau = z0_target_sg + noise * sigma.view(b, 1, 1, 1)
    z_tau_sg = z_tau.detach()  # Eq. (8): sg() applied to the noised sample too

    f_pred = denoiser.raw_network_output(z_tau_sg, sigma, z0_past, a_past)
    c_skip, c_out, _ = denoiser.precond_coeffs(sigma)

    target = (z0_target_sg - c_skip * z_tau_sg) / c_out
    loss = F.mse_loss(f_pred, target)
    return loss


def reward_end_loss(
    reward_logits: torch.Tensor,  # (B, T, 3)
    term_logits: torch.Tensor,    # (B, T)
    rewards: torch.Tensor,        # (B, T) raw clipped rewards in {-1,0,1}
    dones: torch.Tensor,          # (B, T) in {0,1}
) -> torch.Tensor:
    """Eq. (9): sum_i CE(r_hat_i, sign(r_i)) + CE(d_hat_i, d_i).

    Reward target class index: sign(r) in {-1,0,1} -> {0,1,2}.
    """
    reward_class = (torch.sign(rewards).long() + 1).clamp(0, 2)
    reward_ce = F.cross_entropy(
        reward_logits.reshape(-1, reward_logits.shape[-1]), reward_class.reshape(-1)
    )
    term_ce = F.binary_cross_entropy_with_logits(term_logits, dones.float())
    return reward_ce + term_ce


def lambda_returns(
    rewards: torch.Tensor,     # (B, H) imagined rewards r_t .. r_{t+H-1}
    values: torch.Tensor,      # (B, H+1) V(s_t) .. V(s_{t+H}) (bootstrap incl.)
    dones: torch.Tensor,       # (B, H) predicted termination in {0,1}
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """R_t^lambda = r_t + gamma*(1-d_t)*[(1-lambda)*V(s_{t+1}) + lambda*R_{t+1}^lambda],
    bootstrapped with V(s_{t+H}) at the imagination horizon H."""
    h = rewards.shape[1]
    returns = torch.zeros_like(rewards)
    next_return = values[:, -1]
    for t in reversed(range(h)):
        not_done = 1.0 - dones[:, t]
        bootstrap = (1 - lam) * values[:, t + 1] + lam * next_return
        next_return = rewards[:, t] + gamma * not_done * bootstrap
        returns[:, t] = next_return
    return returns


def actor_critic_losses(
    log_probs: torch.Tensor,   # (B, H)
    entropies: torch.Tensor,   # (B, H)
    values: torch.Tensor,      # (B, H) V(s_t) for t in imagined trajectory (no bootstrap col)
    returns: torch.Tensor,     # (B, H) lambda-returns, already stop-gradded
    rl_cfg: RLConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """REINFORCE actor loss with normalized advantages + entropy bonus and squared-error critic loss."""
    advantage = (returns - values).detach()
    if advantage.numel() > 1:
        adv_std = advantage.std()
        if adv_std > 1e-5:
            advantage = (advantage - advantage.mean()) / (adv_std + 1e-8)

    actor_loss = -(log_probs * advantage).mean() - rl_cfg.entropy_weight * entropies.mean()
    critic_loss = F.mse_loss(values, returns.detach())
    return actor_loss, critic_loss
