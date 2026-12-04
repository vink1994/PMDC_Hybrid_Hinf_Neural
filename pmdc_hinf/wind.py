"""Standardised wind conditions (Sec. 2.3): IEC 61400-1 extreme operating
gust, Eq. (8), and Kaimal turbulence by spectral superposition, Eq. (9)."""
from __future__ import annotations

import numpy as np

from .config import WindParams


def eog(t: np.ndarray, t0: float, w: WindParams = WindParams()) -> np.ndarray:
    """Extreme operating gust V_EOG(t), Eq. (8); zero outside [t0, t0+T]."""
    tau = t - t0
    T = w.Tgust
    v = -0.37 * w.Vgust * np.sin(3.0 * np.pi * tau / T) * (1.0 - np.cos(2.0 * np.pi * tau / T))
    return np.where((tau >= 0.0) & (tau <= T), v, 0.0)


def kaimal_psd(f: np.ndarray, w: WindParams = WindParams()) -> np.ndarray:
    """One-sided Kaimal spectrum S_u(f), Eq. (9) [(m/s)^2 / Hz]."""
    su = w.sigma_u
    return 4.0 * su ** 2 * w.Lk / w.Vhub / (1.0 + 6.0 * f * w.Lk / w.Vhub) ** (5.0 / 3.0)


def kaimal_turbulence(t: np.ndarray, rng: np.random.Generator,
                      w: WindParams = WindParams()) -> np.ndarray:
    """Longitudinal turbulence v_t(t) by spectral superposition with random
    phases over the band 1/T_sim ... f_max (Sec. 2.3)."""
    T_sim = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    df = 1.0 / T_sim
    f = np.arange(df, w.f_max + 0.5 * df, df)
    amp = np.sqrt(2.0 * kaimal_psd(f, w) * df)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=f.size)
    # chunked evaluation keeps memory bounded for long, finely sampled grids
    v = np.zeros_like(t, dtype=float)
    tt = t - t[0]
    for k0 in range(0, f.size, 64):
        fk = f[k0:k0 + 64]
        v += (amp[k0:k0 + 64, None] *
              np.cos(2.0 * np.pi * fk[:, None] * tt[None, :] + phi[k0:k0 + 64, None])).sum(0)
    return v


def wind_profile(t: np.ndarray, *, turbulence: bool = False, gust_t0: float | None = None,
                 seed: int | None = None, w: WindParams = WindParams()) -> np.ndarray:
    """Hub wind V(t) = V_hub + V_EOG(t) + v_t(t)."""
    V = np.full_like(t, w.Vhub, dtype=float)
    if gust_t0 is not None:
        V = V + eog(t, gust_t0, w)
    if turbulence:
        V = V + kaimal_turbulence(t, np.random.default_rng(seed), w)
    return V
