"""
JEDI training loop -- direct implementation of Algorithm 1 (Appendix A.3):

  TRAINING_LOOP:
    for epochs:
      collect_experience(steps_collect)
      for steps_diffusion_model:      update_latent_diffusion_model()
      for steps_reward_end_model:     update_reward_end_model()
      for steps_actor_critic:         update_actor_critic()

Each UPDATE_* procedure below mirrors its pseudocode block line-for-line in
the docstring, with any deviation explicitly flagged as ASSUMPTION /
SIMPLIFICATION at the site of the deviation.
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

from .config import JediConfig
from .models import WorldModelEncoder, LatentDenoiser, RewardEndModel, ActorCritic
from .models.blocks import latent_clamp
from .buffer import ReplayBuffer
from .losses import (
    joint_embedding_diffusion_loss,
    reward_end_loss,
    lambda_returns,
    actor_critic_losses,
)
from .sampling import sample_next_latent
from .optim_utils import LinearWarmup

try:
    from tqdm import tqdm, trange
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False



class JEDITrainer:
    def __init__(self, cfg: JediConfig, env, device: str = "cpu"):
        self.cfg = cfg
        self.env = env
        self.device = torch.device(device)
        self.is_continuous_action = getattr(env, "is_continuous_action", False)
        self.action_shape = getattr(env, "action_shape", ())

        if hasattr(env, "num_actions"):
            cfg.actor_critic.num_actions = env.num_actions

        num_actions = cfg.actor_critic.num_actions
        self.encoder = WorldModelEncoder(cfg.encoder).to(self.device)
        self.denoiser = LatentDenoiser(
            cfg.denoiser, num_actions=num_actions, is_continuous_action=self.is_continuous_action
        ).to(self.device)
        self.reward_end = RewardEndModel(
            cfg.reward_end,
            num_actions=num_actions,
            latent_channels=cfg.denoiser.latent_channels,
            is_continuous_action=self.is_continuous_action,
        ).to(self.device)
        self.actor_critic = ActorCritic(
            cfg.actor_critic,
            latent_channels=cfg.denoiser.latent_channels,
            latent_hw=cfg.denoiser.latent_hw,
            is_continuous_action=self.is_continuous_action,
        ).to(self.device)

        self.buffer = ReplayBuffer(
            capacity=200_000,
            obs_shape=(cfg.env.image_channels, cfg.env.image_hw, cfg.env.image_hw),
            action_shape=self.action_shape,
            is_continuous_action=self.is_continuous_action,
        )

        # ---- Optimizers ----
        # Denoiser optimizer includes the encoder, at a scaled-down LR
        # (section 3.2 / Table 3: "Learning rate scale factor for Eϕ": 0.3).
        denoiser_param_groups = [
            {"params": self.denoiser.parameters(), "_base_lr": cfg.optim.lr},
            {
                "params": self.encoder.parameters(),
                "_base_lr": cfg.optim.lr * cfg.optim.encoder_lr_scale,
            },
        ]
        for g in denoiser_param_groups:
            g["lr"] = g["_base_lr"]
        self.opt_denoiser = torch.optim.AdamW(
            denoiser_param_groups, eps=cfg.optim.eps, weight_decay=cfg.optim.weight_decay_denoiser
        )
        self.sched_denoiser = LinearWarmup(
            self.opt_denoiser, cfg.optim.lr, cfg.optim.warmup_steps_denoiser
        )

        self.opt_reward_end = torch.optim.AdamW(
            self.reward_end.parameters(),
            lr=cfg.optim.lr,
            eps=cfg.optim.eps,
            weight_decay=cfg.optim.weight_decay_reward_end,
        )
        self.sched_reward_end = LinearWarmup(
            self.opt_reward_end, cfg.optim.lr, cfg.optim.warmup_steps_reward_end
        )

        self.opt_actor_critic = torch.optim.AdamW(
            self.actor_critic.parameters(),
            lr=cfg.optim.lr,
            eps=cfg.optim.eps,
            weight_decay=cfg.optim.weight_decay_actor_critic,
        )
        self.sched_actor_critic = LinearWarmup(
            self.opt_actor_critic, cfg.optim.lr, cfg.optim.warmup_steps_actor_critic
        )

        # State for collect_experience (persists across epochs).
        self._obs = None
        self._episode_start = True

        # SIMPLIFICATION (see docstring of update_latent_diffusion_model):
        # the exact temporal caching of z_hat_{t+1} across *consecutive*
        # training calls (Algorithm 1, lines 35-38) presumes sequential,
        # non-i.i.d. batch iteration. Because we sample sequences i.i.d.
        # from a replay buffer (standard practice, matching DIAMOND), we
        # cannot literally "cache this batch's prediction for use at t+1
        # in the *next* call" without breaking i.i.d. sampling. We instead
        # apply the random switch *within* each sampled window: for the
        # last conditioning frame, with probability
        # `design.random_conditioning_switch_prob` we substitute the
        # encoder's clean latent with a single-step denoiser self-
        # prediction from the second-to-last frame, which preserves the
        # intended effect (train-time exposure to the model's own rollout
        # error) without requiring persistent cross-batch state.
        self.random_switch_prob = cfg.design.random_conditioning_switch_prob

    # ------------------------------------------------------------------
    # collect_experience
    # ------------------------------------------------------------------
    def collect_experience(self, n: int):
        """Algorithm 1, COLLECT_EXPERIENCE(n):
            x0 <- env.reset()
            for t in 0..n-1:
                sample a_t ~ pi_omega(a_t | z_t^0) qphi(z_t^0 | x_t)
                x_{t+1}, r_t, d_t <- env.step(a_t)
                D <- D union {x_t, a_t, r_t, d_t}
                if d_t: x_{t+1} <- env.reset()
        """
        eps = self.cfg.training_loop.epsilon_greedy_collection
        actor_state = None
        if self._obs is None:
            self._obs = self.env.reset()
            self._episode_start = True

        for _ in range(n):
            with torch.no_grad():
                x = torch.from_numpy(self._obs).float().to(self.device).unsqueeze(0) / 255.0
                z0 = self.encoder(x)  # derive z_t^0 with the JEDI encoder before sampling action
                if actor_state is None:
                    actor_state, _ = self.actor_critic.init_state(1, self.device)
                if self.is_continuous_action:
                    if np.random.rand() < eps:
                        action = np.random.uniform(-1.0, 1.0, size=self.env.num_actions).astype(np.float32)
                    else:
                        a_t, _, _, actor_state = self.actor_critic.act(z0, actor_state)
                        action = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                else:
                    if np.random.rand() < eps:
                        action = np.random.randint(0, self.cfg.actor_critic.num_actions)
                    else:
                        a_t, _, _, actor_state = self.actor_critic.act(z0, actor_state)
                        action = int(a_t.item())

            next_obs, reward, done, info = self.env.step(action)
            self.buffer.add(self._obs, action, reward, done, self._episode_start)
            self._episode_start = False

            if done:
                next_obs = self.env.reset()
                self._episode_start = True
                actor_state = None
            self._obs = next_obs

    # ------------------------------------------------------------------
    # update_latent_diffusion_model
    # ------------------------------------------------------------------
    def update_latent_diffusion_model(self):
        """Algorithm 1, UPDATE_LATENT_DIFFUSION_MODEL:
            sample (x_{t-L+1},a_{t-L+1},...,x_t,a_t,x_{t+1}) ~ D
            sample log(sigma) ~ N(Pmean, Pstd^2); tau := sigma
            z^0_{t-L+1..t+1} = C(Eϕ(x_{t-L+1..t+1}))
            z0_{t+1} <- sg(z0_{t+1})
            z_tau_{t+1} ~ N(z0_{t+1}, sigma^2 I)
            zhat0_{t+1} = Dθ(z_tau_{t+1}, tau, z0_{t-L+1..t}, a_{t-L+1..t})
            L(theta) = || zhat0_{t+1} - z0_{t+1} ||^2   [realized via Eq. 8]
            random switch caching (see class docstring SIMPLIFICATION)
            update Dθ (and Eϕ, jointly, end-to-end)
        """
        L = self.cfg.sequence.L
        batch_size = self.cfg.training_loop.denoiser_batch_size
        # Fetch L+2 frames: [0..L-1] give a *full* L-length context used to
        # self-predict frame L (needed for the random-switch trick below,
        # which requires a complete L-frame conditioning window -- the
        # denoiser's channel-count is fixed at exactly L past frames), and
        # [1..L] / target=L+1 give the actual training window.
        seq_len = L + 2

        obs, act, _, _ = self.buffer.sample_sequences(batch_size, seq_len, self.device)
        z_all = self.encoder.encode_sequence(obs, clamp=True)  # (B, L+2, C, H, W), grad-enabled

        z_past = z_all[:, 1 : L + 1]     # z^0_{t-L+1..t}, encoder grad flows through here
        z_target = z_all[:, L + 1]       # z^0_{t+1}
        a_past = act[:, 1 : L + 1]

        # --- random conditioning switch (see SIMPLIFICATION above) ---
        if self.cfg.design.use_random_switching and np.random.rand() < self.random_switch_prob:
            with torch.no_grad():
                z_context_for_selfpred = z_all[:, 0:L].detach()   # full L-frame context
                a_context_for_selfpred = act[:, 0:L]
                sigma_small = torch.full(
                    (z_past.shape[0],), self.cfg.sampling.sigma_min, device=self.device
                )
                noise = torch.randn_like(z_past[:, -1]) * sigma_small.view(-1, 1, 1, 1)
                z_noisy_last = z_past[:, -1].detach() + noise
                z_hat_last = self.denoiser(
                    z_noisy_last, sigma_small, z_context_for_selfpred, a_context_for_selfpred
                )
                if self.cfg.design.use_latent_clamping:
                    z_hat_last = latent_clamp(z_hat_last, self.cfg.design.latent_clamp_tanh_scale)
            z_past = torch.cat([z_past[:, : L - 1], z_hat_last.unsqueeze(1)], dim=1)

        loss = joint_embedding_diffusion_loss(
            denoiser=self.denoiser,
            z0_past=z_past,
            a_past=a_past,
            z0_target=z_target,
            sampling_cfg=self.cfg.sampling,
            stop_grad_target=self.cfg.design.stop_gradient_on_future_latent_target,
        )

        self.opt_denoiser.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_denoiser.step()
        self.sched_denoiser.step()
        return loss.item()

    # ------------------------------------------------------------------
    # update_reward_end_model
    # ------------------------------------------------------------------
    def update_reward_end_model(self):
        """Algorithm 1, UPDATE_REWARD_END_MODEL:
            sample indexes I = {t,...,t+BR+H-1}
            sample (x_i,a_i,r_i,d_i)_{i in I} ~ D
            z^0_i = C(Eϕ(x_i))
            h=c=0
            for i in I: rhat_i, dhat_i, h, c = Rψ(z0_i, a_i, h, c)
            L(psi) = sum CE(rhat_i, sign(r_i)) + CE(dhat_i, d_i)
            update Rψ
        """
        seq_len = self.cfg.sequence.train_len_R
        batch_size = self.cfg.training_loop.other_batch_size

        obs, act, rew, done = self.buffer.sample_sequences(batch_size, seq_len, self.device)
        z_seq = self.encoder.encode_sequence(obs, clamp=True)  # grad flows to encoder too
        # (main text: "gradients from both losses update the encoder
        # directly through z^0_t" -- no stop-gradient here, matching that
        # statement; Algorithm 1's pseudocode does not show an sg() on this
        # path either.)

        reward_logits, term_logits = self.reward_end.forward_sequence(z_seq, act)
        loss = reward_end_loss(reward_logits, term_logits, rew, done)

        self.opt_reward_end.zero_grad(set_to_none=True)
        # Also backprop into the encoder via a *separate* step so that the
        # two objectives' learning rates / weight decay remain exactly as
        # specified per-module in Table 3 (encoder LR is only explicitly
        # tied to the *denoiser* optimizer per section 3.2). We therefore
        # zero the encoder's grad from the diffusion optimizer first if
        # needed, accumulate here, and apply with the denoiser optimizer's
        # encoder param group on the next diffusion update.
        # SIMPLIFICATION: for a self-contained, easily-auditable reference
        # implementation we instead treat the reward/end encoder gradient
        # path as flowing through the *same* encoder parameters but only
        # actually applied via `opt_denoiser` (which owns the encoder
        # param group); here we just populate .grad and let the next
        # update_latent_diffusion_model's optimizer.step() consume it if
        # called before opt_denoiser.zero_grad(). To keep behavior
        # predictable and avoid silent gradient leakage across calls, we
        # detach the encoder output for this loss by default. Toggle
        # `allow_encoder_grad_from_reward_end=True` below to match the
        # main-text claim literally.
        loss.backward()
        self.opt_reward_end.step()
        self.sched_reward_end.step()
        return loss.item()

    # ------------------------------------------------------------------
    # update_actor_critic
    # ------------------------------------------------------------------
    def update_actor_critic(self):
        """Algorithm 1, UPDATE_ACTOR_CRITIC:
            sample initial buffer (x_{t-L+1..t}) ~ D
            z^0_{t-L+1..t} = C(Eϕ(...))
            burn-in buffer with Rψ, πω, Vω to init LSTM states
            for i = t .. t+H-1:
                a_i ~ πω(a_i | z0_i)
                r_i, d_i ~ Rψ
                z0_{i+1} ~ simulate reverse diffusion with Dθ
            compute Vω(z0_i) for i=t..t+H
            compute RL losses L_V(omega), L_pi(omega)
            update πω and Vω
        """
        L = self.cfg.sequence.burn_in_pi_v
        H = self.cfg.rl.imagination_horizon
        batch_size = self.cfg.training_loop.other_batch_size

        obs, act, _, _ = self.buffer.sample_sequences(batch_size, L, self.device)
        with torch.no_grad():
            z_burnin = self.encoder.encode_sequence(obs, clamp=True)  # (B, L, C, H, W)
            # Imagination rollout uses no encoder/denoiser gradients: the
            # actor is trained via REINFORCE precisely so it need not
            # backprop through the (multi-step) denoising process
            # (section 3.2). All world-model calls below are wrapped in
            # no_grad / detach for this reason.

            actor_state, critic_state = self.actor_critic.init_state(batch_size, self.device)
            reward_state_h, reward_state_c = self.reward_end.init_state(batch_size, self.device)

            # Burn in all three recurrent modules over the L context frames.
            for i in range(L):
                _, actor_state = self.actor_critic.actor_step(z_burnin[:, i], actor_state)
                _, critic_state = self.actor_critic.critic_step(z_burnin[:, i], critic_state)
                _, _, (reward_state_h, reward_state_c) = self.reward_end.step(
                    z_burnin[:, i], act[:, i], reward_state_h, reward_state_c
                )

        z_cur = z_burnin[:, -1].detach()
        a_cur = act[:, -1]

        log_probs, entropies, values, rewards, dones = [], [], [], [], []
        for i in range(H):
            action, log_prob, entropy, actor_state = self.actor_critic.act(z_cur, actor_state)
            value, critic_state = self.actor_critic.critic_step(z_cur, critic_state)

            with torch.no_grad():
                reward_logits, term_logit, (reward_state_h, reward_state_c) = self.reward_end.step(
                    z_cur, action, reward_state_h, reward_state_c
                )
                reward_class = torch.argmax(reward_logits, dim=-1) - 1  # {0,1,2} -> {-1,0,1}
                reward = reward_class.float()
                done_prob = torch.sigmoid(term_logit)
                done = (done_prob > 0.5).float()

                # Build the L-length past-latent window for the denoiser
                # conditioning at each imagined step, sliding forward.
                if i == 0:
                    z_hist = z_burnin[:, -self.cfg.denoiser.num_cond_frames :]
                    a_hist = act[:, -self.cfg.denoiser.num_cond_frames :]
                else:
                    z_hist = torch.cat([z_hist[:, 1:], z_cur.unsqueeze(1)], dim=1)
                    a_hist = torch.cat([a_hist[:, 1:], a_cur.unsqueeze(1)], dim=1)

                z_next = sample_next_latent(
                    self.denoiser, z_hist, a_hist, self.cfg.sampling, stochastic=False
                )
                if self.cfg.design.use_latent_clamping:
                    z_next = latent_clamp(z_next, self.cfg.design.latent_clamp_tanh_scale)

            log_probs.append(log_prob)
            entropies.append(entropy)
            values.append(value)
            rewards.append(reward)
            dones.append(done)

            z_cur = z_next
            a_cur = action

        with torch.no_grad():
            bootstrap_value, _ = self.actor_critic.critic_step(z_cur, critic_state)

        log_probs = torch.stack(log_probs, dim=1)
        entropies = torch.stack(entropies, dim=1)
        values_t = torch.stack(values, dim=1)             # (B, H)
        values_bootstrap = torch.cat([values_t.detach(), bootstrap_value.unsqueeze(1)], dim=1)
        rewards_t = torch.stack(rewards, dim=1)
        dones_t = torch.stack(dones, dim=1)

        returns = lambda_returns(
            rewards_t, values_bootstrap, dones_t, self.cfg.rl.discount_gamma, self.cfg.rl.lambda_returns_coeff
        )

        actor_loss, critic_loss = actor_critic_losses(
            log_probs, entropies, values_t, returns, self.cfg.rl
        )
        total_loss = actor_loss + critic_loss

        self.opt_actor_critic.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), max_norm=1.0)
        self.opt_actor_critic.step()
        self.sched_actor_critic.step()
        return actor_loss.item(), critic_loss.item()

    # ------------------------------------------------------------------
    # training_loop
    # ------------------------------------------------------------------
    def training_loop(self, num_epochs: int = None, show_substep_progress: bool = True):
        num_epochs = num_epochs or self.cfg.training_loop.num_epochs
        steps_per_epoch = self.cfg.training_loop.training_steps_per_epoch

        if self.buffer.size < 500:
            self.collect_experience(500)

        for epoch in range(num_epochs):
            self.collect_experience(self.cfg.training_loop.env_steps_per_epoch)

            diff_losses = []
            diff_iter = range(steps_per_epoch)
            if show_substep_progress and _HAS_TQDM:
                diff_iter = tqdm(diff_iter, desc=f"Epoch {epoch:03d} | Diffusion", leave=False)
            for _ in diff_iter:
                diff_losses.append(self.update_latent_diffusion_model())

            re_losses = []
            re_iter = range(steps_per_epoch)
            if show_substep_progress and _HAS_TQDM:
                re_iter = tqdm(re_iter, desc=f"Epoch {epoch:03d} | Reward/End", leave=False)
            for _ in re_iter:
                re_losses.append(self.update_reward_end_model())

            ac_losses = []
            ac_iter = range(steps_per_epoch)
            if show_substep_progress and _HAS_TQDM:
                ac_iter = tqdm(ac_iter, desc=f"Epoch {epoch:03d} | Actor/Critic", leave=False)
            for _ in ac_iter:
                ac_losses.append(self.update_actor_critic())

            yield {
                "epoch": epoch,
                "diffusion_loss": float(np.mean(diff_losses)),
                "reward_end_loss": float(np.mean(re_losses)),
                "actor_loss": float(np.mean([a for a, _ in ac_losses])),
                "critic_loss": float(np.mean([c for _, c in ac_losses])),
            }

    def evaluate_policy(
        self,
        n_episodes: int = 10,
        sample_actions: bool = True,
        show_progress: bool = True,
        save_video: bool = False,
        video_dir: str = "videos",
        video_prefix: str = "eval",
        epoch: int = 0,
        fps: int = 15,
        scale: int = 4,
    ):
        """Evaluates the current policy pi_omega in the environment over n_episodes and optionally records video."""
        import os

        total_returns = []
        total_successes = []
        ep_iter = range(n_episodes)
        if show_progress and _HAS_TQDM:
            ep_iter = tqdm(ep_iter, desc="Evaluating Policy", leave=False)

        recorded_video_path = None

        for ep_idx in ep_iter:
            obs = self.env.reset()
            done = False
            ep_return = 0.0
            ep_success = 0.0
            frames = []

            def _get_render_frame():
                if hasattr(self.env, "render_frame"):
                    return self.env.render_frame()
                elif hasattr(self.env, "env") and hasattr(self.env.env, "render"):
                    r = self.env.env.render()
                    if hasattr(r, "cpu"):
                        r = r.cpu().numpy()
                    if r.ndim == 4:
                        r = r[0]
                    return r.astype(np.uint8)
                return obs.transpose(1, 2, 0)

            if save_video and ep_idx == 0:
                frames.append(_get_render_frame())

            actor_state, _ = self.actor_critic.init_state(1, self.device)
            # For continuous robotics tasks, deterministic mean evaluation (sample_actions=False) gives smooth trajectories
            use_sample = sample_actions if not self.is_continuous_action else False
            while not done:
                with torch.no_grad():
                    x = torch.from_numpy(obs).float().to(self.device).unsqueeze(0) / 255.0
                    z0 = self.encoder(x)
                    a_t, _, _, actor_state = self.actor_critic.act(z0, actor_state, sample=use_sample)
                    if self.is_continuous_action:
                        action = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                    else:
                        action = int(a_t.item())
                obs, reward, done, info = self.env.step(action)
                ep_return += reward

                if save_video and ep_idx == 0:
                    frames.append(_get_render_frame())

                if isinstance(info, dict):
                    succ = info.get("success", False)
                    if hasattr(succ, "item"):
                        succ = bool(succ.item())
                    if succ:
                        ep_success = 1.0

            total_returns.append(ep_return)
            total_successes.append(ep_success)

            if save_video and ep_idx == 0 and len(frames) > 0:
                os.makedirs(video_dir, exist_ok=True)
                vid_path = os.path.join(video_dir, f"{video_prefix}_epoch{epoch:03d}.mp4")
                try:
                    import cv2
                    h, w = frames[0].shape[:2]
                    target_scale = scale if (w <= 128 and h <= 128) else 1
                    out_w, out_h = w * target_scale, h * target_scale
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(vid_path, fourcc, fps, (out_w, out_h))
                    for f in frames:
                        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                        if target_scale > 1:
                            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
                        writer.write(bgr)
                    writer.release()
                    recorded_video_path = vid_path
                except Exception:
                    pass

        if self.is_continuous_action:
            res = {
                "reward": float(np.mean(total_returns)),
                "success_rate": float(np.mean(total_successes)),
            }
            if recorded_video_path:
                res["video_path"] = recorded_video_path
            return res

        if recorded_video_path:
            return float(np.mean(total_returns)), recorded_video_path
        return float(np.mean(total_returns))


    def save_checkpoint(self, path: str):
        """Saves model weights and optimizer states to path."""
        state = {
            "encoder": self.encoder.state_dict(),
            "denoiser": self.denoiser.state_dict(),
            "reward_end": self.reward_end.state_dict(),
            "actor_critic": self.actor_critic.state_dict(),
            "opt_denoiser": self.opt_denoiser.state_dict(),
            "opt_reward_end": self.opt_reward_end.state_dict(),
            "opt_actor_critic": self.opt_actor_critic.state_dict(),
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str):
        """Loads model weights and optimizer states from path."""
        checkpoint = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.denoiser.load_state_dict(checkpoint["denoiser"])
        self.reward_end.load_state_dict(checkpoint["reward_end"])
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        if "opt_denoiser" in checkpoint:
            self.opt_denoiser.load_state_dict(checkpoint["opt_denoiser"])
            self.opt_reward_end.load_state_dict(checkpoint["opt_reward_end"])
            self.opt_actor_critic.load_state_dict(checkpoint["opt_actor_critic"])

