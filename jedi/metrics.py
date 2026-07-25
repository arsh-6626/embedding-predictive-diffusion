"""
Metrics from section 4 / Appendix B.1.

- Human-Normalized Score (HNS):
      HNS = (S_agent - S_random) / (S_human - S_random)
- Mean, IQM, Optimality Gap: computed following Agarwal et al. 2021 [44] as
  cited by the paper (IQM = mean of the middle 50% of per-run HNS values;
  Optimality Gap = E[max(1 - HNS, 0)]).
- Har-HNS (Eq. 10):
      Har-HNS = ( (1/N) * sum_i 1/(HNS_i + 0.1) )^{-1}
  a harmonic mean over per-game *average* HNS with a 0.1 stability offset.

ASSUMPTION: bootstrap confidence-interval computation (used for the error
bars in Fig. 4) is standard percentile bootstrap over per-run HNS values,
following Agarwal et al. 2021's released `rliable` methodology, which the
paper cites by name but whose exact resampling code is not reproduced in
the paper text. We implement plain percentile bootstrap here as the
standard, literature-consistent choice.
"""
from typing import Sequence
import numpy as np


ATARI100K_SCORES = {
    "Alien": {"random": 227.8, "human": 7127.7},
    "Amidar": {"random": 5.8, "human": 1719.5},
    "Assault": {"random": 222.4, "human": 742.0},
    "Asterix": {"random": 210.0, "human": 8503.3},
    "BankHeist": {"random": 14.2, "human": 753.1},
    "BattleZone": {"random": 2360.0, "human": 37187.5},
    "Boxing": {"random": 0.1, "human": 12.1},
    "Breakout": {"random": 1.7, "human": 30.5},
    "ChopperCommand": {"random": 811.0, "human": 7387.8},
    "CrazyClimber": {"random": 10780.5, "human": 35829.4},
    "DemonAttack": {"random": 152.1, "human": 1971.0},
    "Freeway": {"random": 0.0, "human": 29.6},
    "Frostbite": {"random": 65.2, "human": 4334.7},
    "Gopher": {"random": 257.6, "human": 2412.5},
    "Hero": {"random": 1027.0, "human": 30826.4},
    "Jamesbond": {"random": 29.0, "human": 302.8},
    "Kangaroo": {"random": 52.0, "human": 3035.0},
    "Krull": {"random": 1598.0, "human": 2665.5},
    "KungFuMaster": {"random": 258.5, "human": 22736.3},
    "MsPacman": {"random": 307.3, "human": 6951.6},
    "Pong": {"random": -20.7, "human": 14.6},
    "PrivateEye": {"random": 24.9, "human": 69571.3},
    "Qbert": {"random": 163.9, "human": 13455.0},
    "RoadRunner": {"random": 11.5, "human": 7845.0},
    "Seaquest": {"random": 68.4, "human": 42054.7},
    "UpNDown": {"random": 533.4, "human": 11693.2},
}


def human_normalized_score(s_agent: float, s_random: float, s_human: float) -> float:
    return (s_agent - s_random) / (s_human - s_random)


def compute_game_hns(game_name: str, s_agent: float) -> float:
    """Computes HNS for a specific Atari100k game."""
    # Clean game name if passed as ALE/Boxing-v5
    clean_name = game_name.replace("ALE/", "").replace("-v5", "")
    if clean_name in ATARI100K_SCORES:
        ref = ATARI100K_SCORES[clean_name]
        return human_normalized_score(s_agent, ref["random"], ref["human"])
    return s_agent



def har_hns(hns_per_game: Sequence[float], offset: float = 0.1) -> float:
    hns = np.asarray(hns_per_game, dtype=np.float64)
    inv_mean = np.mean(1.0 / (hns + offset))
    return 1.0 / inv_mean


def optimality_gap(hns_runs: Sequence[float]) -> float:
    hns = np.asarray(hns_runs, dtype=np.float64)
    return np.mean(np.maximum(1.0 - hns, 0.0))


def interquartile_mean(hns_runs: Sequence[float]) -> float:
    hns = np.sort(np.asarray(hns_runs, dtype=np.float64))
    n = len(hns)
    lo, hi = n / 4.0, 3 * n / 4.0
    lo_i, hi_i = int(np.floor(lo)), int(np.ceil(hi))
    middle = hns[lo_i:hi_i]
    if len(middle) == 0:
        return float(np.mean(hns))
    return float(np.mean(middle))


def bootstrap_ci(
    values: Sequence[float], stat_fn, n_boot: int = 2000, ci: float = 0.95, seed: int = 0
):
    """Percentile bootstrap CI for an arbitrary statistic function."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        boot_stats[i] = stat_fn(sample)
    alpha = (1 - ci) / 2
    lo = np.quantile(boot_stats, alpha)
    hi = np.quantile(boot_stats, 1 - alpha)
    point = stat_fn(values)
    return point, lo, hi
