"""Standard scenarios of Sec. 5."""
from __future__ import annotations

import numpy as np

from .config import DEFAULT, Config
from .simulate import make_scenario, Scenario
from .wind import wind_profile


def step_load(cfg: Config = DEFAULT, noise: bool = True, seed: int = 0, t_end=None) -> Scenario:
    """Tuning scenario / Fig. 3: 0 -> 30 rad/s step at 0.05 s and a 0.15 N m
    load step at 0.6 s, constant wind of 11 m/s (3P loading present)."""
    tp = cfg.tuning
    return make_scenario(tp.t_end if t_end is None else t_end, Ts=cfg.sim.Ts,
                         ref=lambda t: tp.ref_step * (t >= tp.t_ref),
                         load_steps=[(tp.t_load, tp.load_step)], noise=noise, seed=seed)


GUST_T0 = 1.0          # EOG start [s]
GUST_REF = 60.0        # held reference in the gust-rejection scenario [rad/s]
GUST_RAMP = 0.3        # [s]
WIND_T_END = GUST_T0 + DEFAULT.wind.Tgust + 0.5   # 12 s
GUST_WINDOW = (0.5, WIND_T_END)                   # metric window [s]


def gust_rejection(seed: int, cfg: Config = DEFAULT, noise: bool = True) -> Scenario:
    """Sec. 5.4, scenario 1: reference held at 60 rad/s after a 0.3 s ramp,
    EOG at 1 s plus an independent Kaimal turbulence realisation."""
    ref = lambda t: GUST_REF * np.clip(t / GUST_RAMP, 0.0, 1.0)
    V = lambda t: wind_profile(t, turbulence=True, gust_t0=GUST_T0, seed=seed, w=cfg.wind)
    return make_scenario(WIND_T_END, Ts=cfg.sim.Ts, ref=ref, V=V, noise=noise,
                         seed=10_000 + seed, psi0=0.0)


# pitch-rate profile: (time [s], reference [rad/s]) break points, linear in between
PROFILE = np.array([
    [0.0, 0.0], [0.5, 0.0], [1.5, 80.0], [3.0, 80.0], [4.5, -40.0], [5.5, -40.0],
    [6.5, 40.0], [8.0, 40.0], [9.0, 80.0], [10.0, 80.0], [11.0, 0.0], [WIND_T_END, 0.0],
])


def pitch_profile(seed: int, cfg: Config = DEFAULT, noise: bool = True) -> Scenario:
    """Sec. 5.4, scenario 2: pitch-rate profile with ramps between -40 and
    80 rad/s under the same wind conditions as scenario 1."""
    ref = lambda t: np.interp(t, PROFILE[:, 0], PROFILE[:, 1])
    V = lambda t: wind_profile(t, turbulence=True, gust_t0=GUST_T0, seed=seed, w=cfg.wind)
    return make_scenario(WIND_T_END, Ts=cfg.sim.Ts, ref=ref, V=V, noise=noise,
                         seed=20_000 + seed, psi0=0.0)
