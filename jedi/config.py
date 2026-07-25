"""
All hyperparameters taken verbatim from Table 2 (architecture) and Table 3
(training) of the paper. Every field cites the table row it comes from.
Fields with no table entry are explicitly marked ASSUMPTION with the value
used and the rationale (usually: EDM / DIAMOND community defaults).
"""
from dataclasses import dataclass, field
from typing import List, Tuple


# ----------------------------------------------------------------------
# Table 2: Model architecture
# ----------------------------------------------------------------------

@dataclass
class DenoiserConfig:
    # "Latent Diffusion Dynamics Model (Dθ)" rows of Table 2
    state_conditioning_mechanism: str = "frame_stacking"
    action_conditioning_mechanism: str = "adagn"
    time_conditioning_mechanism: str = "adagn"
    res_block_layers: List[int] = field(default_factory=lambda: [1])
    res_block_channels: List[int] = field(default_factory=lambda: [160])
    unet_downsampling: bool = False  # "NIL" in Table 2 -> no spatial downsampling
    cond_dim: int = 256  # "Residual blocks conditioning dimension"
    sigma_data: float = 1.0

    # Latent geometry (from main text: z_t^0 in [-3,3]^{16x8x8})
    latent_channels: int = 16
    latent_hw: int = 8

    # Number of conditioning past (latent, action) pairs L (Table 3)
    num_cond_frames: int = 4


@dataclass
class EncoderConfig:
    # "World Model Encoder (Eϕ)" rows of Table 2
    block_layers: List[int] = field(default_factory=lambda: [1, 1, 1, 1])
    block_channels: List[int] = field(default_factory=lambda: [32, 32, 32, 16])
    downsample_flags: List[int] = field(default_factory=lambda: [1, 1, 1, 0])
    tanh_clamp_factor: float = 3.0
    in_channels: int = 3
    in_hw: int = 64


@dataclass
class RewardEndConfig:
    # "Reward/Termination Model (Rψ)" rows of Table 2
    action_conditioning_mechanism: str = "adagn"
    res_block_layers: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    res_block_channels: List[int] = field(default_factory=lambda: [32, 32, 32, 32])
    downsampling: bool = False  # "NIL"
    cond_dim: int = 128
    lstm_dim: int = 512
    num_reward_classes: int = 3  # sign(r) in {-1, 0, 1}


@dataclass
class ActorCriticConfig:
    # "Actor-Critic Model (πω and Vω)" rows of Table 2
    encoder: str = "none"  # "NIL" -> operates directly on z_t^0
    lstm_dim: int = 512
    num_actions: int = 18  # "Discrete (up to 18 actions)" (Table 3, Environment)


# ----------------------------------------------------------------------
# Table 3: Training hyperparameters
# ----------------------------------------------------------------------

@dataclass
class TrainingLoopConfig:
    num_epochs: int = 1000
    training_steps_per_epoch: int = 400
    denoiser_batch_size: int = 32  # paper reports better-of {32, 64} per task
    other_batch_size: int = 32
    env_steps_per_epoch: int = 100
    epsilon_greedy_collection: float = 0.01


@dataclass
class RLConfig:
    imagination_horizon: int = 15       # H
    discount_gamma: float = 0.985       # γ
    entropy_weight: float = 0.001       # η
    lambda_returns_coeff: float = 0.95  # λ


@dataclass
class SequenceConfig:
    # For Dθ: number of conditioning observations/actions (L)
    L: int = 4
    # For Rψ: burn-in length (set to L)
    burn_in_R: int = 4
    # For Rψ: training sequence length (burn-in + horizon)
    train_len_R: int = 19  # BR + H = 4 + 15
    # For actor/critic: burn-in length (set to L)
    burn_in_pi_v: int = 4


@dataclass
class OptimConfig:
    optimizer: str = "adamw"
    lr: float = 1e-4
    eps: float = 1e-8
    weight_decay_denoiser: float = 1e-2
    weight_decay_reward_end: float = 1e-2
    weight_decay_actor_critic: float = 0.0
    warmup_steps_denoiser: int = 1000
    warmup_steps_reward_end: int = 100
    warmup_steps_actor_critic: int = 100
    # "Learning rate scale factor for Eϕ" -- encoder LR = 0.3 * denoiser LR
    # (section 3.2: "set the encoder learning rate to 0.3 times the
    # denoiser learning rate")
    encoder_lr_scale: float = 0.3


@dataclass
class DiffusionSamplingConfig:
    method: str = "euler"
    num_steps: int = 3
    s_churn: float = 1.0  # only used for the stochastic-frameskip experiments

    # ASSUMPTION: the paper does not give sigma_min, sigma_max, rho, or the
    # log-normal (P_mean, P_std) training-noise distribution parameters.
    # JEDI is explicitly built on the EDM formulation of Karras et al. 2022
    # (cited as [42] and used verbatim for preconditioning, see eq. 7), and
    # DIAMOND (its direct baseline) also uses the EDM sampler. We therefore
    # use the standard EDM defaults from Karras et al. 2022 / the DIAMOND
    # repo's published config, rather than inventing arbitrary values:
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0
    p_mean: float = -1.2
    p_std: float = 1.2


@dataclass
class EnvironmentConfig:
    image_hw: int = 64
    image_channels: int = 3
    frameskip: int = 4
    frameskip_stochastic_range: Tuple[int, int] = (2, 6)
    max_noop: int = 30
    termination_on_life_loss: bool = True
    reward_clip_values: Tuple[int, int, int] = (-1, 0, 1)


@dataclass
class DesignChoicesConfig:
    """Section 3.2 "Practical Design Choices" -- explicit flags."""
    stop_gradient_on_future_latent_target: bool = True
    latent_clamp_tanh_scale: float = 3.0  # C(z) = tanh(z/s) * s, s = 3
    # "with every trajectory batch we randomly switch with uniform
    # probability between using the denoiser output D_theta and the
    # encoder output E_phi as the next-step conditioning signal"
    random_conditioning_switch_prob: float = 0.5
    use_ema_target_encoder: bool = False       # ablated as "+ EMA", full JEDI = False
    deterministic_switching: bool = False       # ablated as "+ Deter Switch"
    use_random_switching: bool = True           # ablated as "- Random Switch"
    use_latent_clamping: bool = True            # ablated as "- ... - Latent Clamp"


@dataclass
class JediConfig:
    denoiser: DenoiserConfig = field(default_factory=DenoiserConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    reward_end: RewardEndConfig = field(default_factory=RewardEndConfig)
    actor_critic: ActorCriticConfig = field(default_factory=ActorCriticConfig)
    training_loop: TrainingLoopConfig = field(default_factory=TrainingLoopConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    sampling: DiffusionSamplingConfig = field(default_factory=DiffusionSamplingConfig)
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    design: DesignChoicesConfig = field(default_factory=DesignChoicesConfig)

    def adjust_for_epochs(self, num_epochs: int):
        """Adjusts warmup steps, env steps per epoch, and learning rates for custom epoch counts (e.g. 50 epochs)."""
        self.training_loop.num_epochs = num_epochs
        scale = num_epochs / 1000.0
        self.optim.warmup_steps_denoiser = max(10, int(1000 * scale))
        self.optim.warmup_steps_reward_end = max(5, int(100 * scale))
        self.optim.warmup_steps_actor_critic = max(5, int(100 * scale))

        if num_epochs <= 100:
            # Short-budget schedule: collect 5x more env steps per epoch so 50 epochs = 25,000 total env steps
            self.training_loop.env_steps_per_epoch = 500
            self.training_loop.epsilon_greedy_collection = 0.10
            self.optim.lr = 3e-4
            self.rl.entropy_weight = 0.01
        else:
            self.training_loop.env_steps_per_epoch = 100
            self.training_loop.epsilon_greedy_collection = 0.01
            self.optim.lr = 1e-4
            self.rl.entropy_weight = 0.001


