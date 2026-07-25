"""
Environment preprocessing per Table 3 ("Environment" rows):
  Image observation dimensions:      64x64x3
  Action space:                      Discrete (up to 18 actions)
  Frameskip:                         4
  Frameskip for Stochastic Experiments: [2, 6]
  Max noop:                          30
  Termination on life loss:          True
  Reward clipping:                   {-1, 0, 1}

Section B.1: "We use the standard Atari v4 setup with frame skip 4, which
matches the protocol used in prior Atari100k world-model evaluations" and
"each run uses the 26-game Atari100k benchmark ... Observations are RGB
frames resized to 64x64."

SIMPLIFICATION: the paper states it reuses the IRIS Atari100k evaluation
protocol/codebase and the DIAMOND library, but neither is bundled here and
no JEDI repo exists to copy exact wrapper code from. `AtariPreprocessWrapper`
below is a standard-practice reconstruction (gymnasium + ale-py) of exactly
the properties Table 3 lists: frameskip, resize, RGB (not grayscale -- the
paper explicitly uses 64x64x3 color observations, unlike the classic
DeepMind grayscale/framestack recipe), max-noop resets, life-loss episode
termination, and reward sign-clipping. It requires `ale-py`/`gymnasium[atari]`
and Atari ROMs to be installed separately (not included here for licensing
reasons) -- see README.md.

`DummyAtariEnv` is a synthetic stand-in (random pixels, random reward/done)
used purely so the rest of the pipeline (buffer, training loop, imagination
rollout) can be exercised end-to-end without ROMs, e.g. in this sandbox's
smoke test in `main.py`. It is NOT a benchmark environment and produces no
meaningful scores.
"""
from typing import Tuple
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

ATARI100K_GAMES = [
    "Alien",
    "Amidar",
    "Assault",
    "Asterix",
    "BankHeist",
    "BattleZone",
    "Boxing",
    "Breakout",
    "ChopperCommand",
    "CrazyClimber",
    "DemonAttack",
    "Freeway",
    "Frostbite",
    "Gopher",
    "Hero",
    "Jamesbond",
    "Kangaroo",
    "Krull",
    "KungFuMaster",
    "MsPacman",
    "Pong",
    "PrivateEye",
    "Qbert",
    "RoadRunner",
    "Seaquest",
    "UpNDown",
]


class AtariPreprocessWrapper:
    """Wraps a gymnasium ALE env per Table 3 specs:
    - 64x64x3 RGB observations
    - Frameskip 4 (or stochastic range [2, 6])
    - Max 30 NOOPs on reset
    - Life-loss episode termination flag
    - Clipped rewards in {-1, 0, 1}
    """

    def __init__(
        self,
        env_id: str,
        image_hw: int = 64,
        frameskip: int = 4,
        max_noop: int = 30,
        termination_on_life_loss: bool = True,
        reward_clip=(-1, 0, 1),
        stochastic_frameskip_range: Tuple[int, int] = None,
    ):
        import gymnasium as gym
        import ale_py
        gym.register_envs(ale_py)

        self.image_hw = image_hw
        self.max_noop = max_noop
        self.termination_on_life_loss = termination_on_life_loss
        self.reward_clip = reward_clip
        self.stochastic_frameskip_range = stochastic_frameskip_range
        self.frameskip = frameskip

        # Format game name if short name given (e.g. "Boxing" -> "ALE/Boxing-v5")
        if not env_id.startswith("ALE/") and not "/" in env_id:
            env_id = f"ALE/{env_id}-v5"

        self.env = gym.make(env_id, frameskip=1, repeat_action_probability=0.0)
        self.num_actions = self.env.action_space.n
        self._lives = None

        # Check if environment requires FIRE action to start (e.g. Breakout)
        meanings = self.env.unwrapped.get_action_meanings()
        self._fire_action = meanings.index("FIRE") if "FIRE" in meanings else None

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if _HAS_CV2:
            return cv2.resize(frame, (self.image_hw, self.image_hw), interpolation=cv2.INTER_AREA)
        else:
            h, w, _ = frame.shape
            ys = (np.linspace(0, h - 1, self.image_hw)).astype(np.int64)
            xs = (np.linspace(0, w - 1, self.image_hw)).astype(np.int64)
            return frame[ys][:, xs]

    def reset(self):
        obs, info = self.env.reset()
        noops = np.random.randint(0, self.max_noop + 1)
        for _ in range(noops):
            obs, _, term, trunc, info = self.env.step(0)  # NOOP action = 0
            if term or trunc:
                obs, info = self.env.reset()

        if self._fire_action is not None:
            obs, _, term, trunc, info = self.env.step(self._fire_action)
            if term or trunc:
                obs, info = self.env.reset()

        self._lives = info.get("lives", None)
        frame = self._resize(obs).transpose(2, 0, 1)  # (3, H, W)
        return frame

    def step(self, action: int):
        if self.stochastic_frameskip_range is not None:
            skip = np.random.randint(*self.stochastic_frameskip_range)
        else:
            skip = self.frameskip

        total_reward = 0.0
        term = trunc = False
        obs = None
        info = {}
        for _ in range(skip):
            obs, r, term, trunc, info = self.env.step(action)
            total_reward += r
            if term or trunc:
                break

        done = term or trunc
        if self.termination_on_life_loss and self._lives is not None:
            lives = info.get("lives", self._lives)
            if lives < self._lives:
                done = True
                if self._fire_action is not None and not (term or trunc):
                    obs, _, _, _, info = self.env.step(self._fire_action)
            self._lives = lives

        clipped = float(np.sign(total_reward)) if total_reward != 0 else 0.0
        frame = self._resize(obs).transpose(2, 0, 1)
        return frame, clipped, done, info


def make_atari_env(
    game_name: str,
    image_hw: int = 64,
    frameskip: int = 4,
    stochastic_frameskip: bool = False,
):
    """Factory function for creating an Atari environment instance."""
    stoch_range = (2, 6) if stochastic_frameskip else None
    return AtariPreprocessWrapper(
        env_id=game_name,
        image_hw=image_hw,
        frameskip=frameskip,
        stochastic_frameskip_range=stoch_range,
    )


class ManiSkillWrapper:
    """Wraps a ManiSkill / ManiSkill2 environment for visual world-modeling with continuous actions."""

    def __init__(self, env_id: str, image_hw: int = 64):
        import sys
        # IPython compatibility patch when IPython attempts to access jedi.settings
        if "jedi" in sys.modules:
            jedi_mod = sys.modules["jedi"]
            if not hasattr(jedi_mod, "settings"):
                class _JediSettings:
                    case_insensitive_completion = True
                jedi_mod.settings = _JediSettings()

        import gymnasium as gym
        import mani_skill.envs

        self.image_hw = image_hw
        self.env = gym.make(env_id, render_mode="rgb_array", obs_mode="rgbd")
        self.is_continuous_action = True
        self.num_actions = self.env.action_space.shape[0]
        self.action_shape = (self.num_actions,)

    def render_frame(self) -> np.ndarray:
        rendered = self.env.render()
        if hasattr(rendered, "cpu"):
            rendered = rendered.cpu().numpy()
        if rendered.ndim == 4:
            rendered = rendered[0]
        return rendered.astype(np.uint8)  # (512, 512, 3) HD frame

    def _extract_frame(self, obs, info=None) -> np.ndarray:
        # Extract RGB frame from ManiSkill sensor_data or render()
        frame = None
        if isinstance(obs, dict) and "sensor_data" in obs:
            for cam_name, cam_data in obs["sensor_data"].items():
                if "rgb" in cam_data:
                    raw_rgb = cam_data["rgb"]
                    if hasattr(raw_rgb, "cpu"):
                        raw_rgb = raw_rgb.cpu().numpy()
                    if raw_rgb.ndim == 4:
                        raw_rgb = raw_rgb[0]
                    frame = raw_rgb.astype(np.uint8)
                    break
        if frame is None:
            rendered = self.env.render()
            if hasattr(rendered, "cpu"):
                rendered = rendered.cpu().numpy()
            if rendered.ndim == 4:
                rendered = rendered[0]
            frame = rendered.astype(np.uint8)

        if _HAS_CV2:
            resized = cv2.resize(frame, (self.image_hw, self.image_hw), interpolation=cv2.INTER_AREA)
        else:
            h, w, _ = frame.shape
            ys = (np.linspace(0, h - 1, self.image_hw)).astype(np.int64)
            xs = (np.linspace(0, w - 1, self.image_hw)).astype(np.int64)
            resized = frame[ys][:, xs]
        return resized.transpose(2, 0, 1)  # (3, H, W)

    def reset(self):
        obs, info = self.env.reset()
        return self._extract_frame(obs, info)

    def step(self, action):
        if hasattr(action, "cpu"):
            action = action.cpu().numpy()
        action = np.asarray(action, dtype=np.float32)
        obs, reward, term, trunc, info = self.env.step(action)
        if hasattr(reward, "item"):
            reward = float(reward.item())
        else:
            reward = float(reward)
        done = bool(term or trunc)
        frame = self._extract_frame(obs, info)
        return frame, reward, done, info


def make_env(
    task_name: str,
    image_hw: int = 64,
    frameskip: int = 4,
    stochastic_frameskip: bool = False,
):
    """Universal factory function creating either an Atari or ManiSkill environment."""
    if any(k in task_name for k in ["PushCube", "PickSingle", "PegInsertion", "TurnFaucet", "Cabinet", "Stack", "ManiSkill"]):
        return ManiSkillWrapper(env_id=task_name, image_hw=image_hw)
    elif task_name.lower() == "dummy":
        return DummyAtariEnv(image_hw=image_hw)
    else:
        return make_atari_env(
            game_name=task_name,
            image_hw=image_hw,
            frameskip=frameskip,
            stochastic_frameskip=stochastic_frameskip,
        )


class DummyAtariEnv:
    """Synthetic environment for pipeline smoke-testing only (no ROMs required)."""

    def __init__(self, num_actions: int = 18, image_hw: int = 64, ep_len: int = 50):
        self.num_actions = num_actions
        self.image_hw = image_hw
        self.ep_len = ep_len
        self.is_continuous_action = False
        self.action_shape = ()
        self._t = 0
        self.rng = np.random.default_rng(0)

    def reset(self):
        self._t = 0
        return self._obs()

    def _obs(self):
        return self.rng.integers(0, 255, size=(3, self.image_hw, self.image_hw), dtype=np.uint8)

    def step(self, action: int):
        self._t += 1
        reward = float(self.rng.choice([-1, 0, 0, 0, 1]))
        done = self._t >= self.ep_len
        return self._obs(), reward, done, {}


