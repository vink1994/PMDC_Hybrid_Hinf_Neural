"""Single configuration file of the benchmark (Table 1 of the manuscript).

All quantities are in SI units unless stated otherwise.  Every script in the
package reads its parameters from here, so a change in this file propagates to
the synthesis, the analysis and all simulations.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
import numpy as np


# ---------------------------------------------------------------------------
# Plant (motor + buck stage + limits)                     -- Table 1, Sec. 2.1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantParams:
    Ra: float = 0.8          # armature resistance [Ohm]
    La: float = 2.0e-3       # armature inductance [H]
    K: float = 0.06          # torque / back-EMF constant [N m / A] = [V s / rad]
    J: float = 2.0e-4        # inertia incl. reflected load [kg m^2]
    B: float = 1.0e-4        # viscous friction [N m s / rad]
    Vin: float = 24.0        # DC bus voltage [V]
    Lf: float = 2.0e-3       # buck filter inductance [H]
    rL: float = 0.05         # buck inductor resistance [Ohm]
    Cf: float = 470e-6       # buck filter capacitance [F]
    dmax: float = 0.95       # duty-cycle limit |d| <= dmax
    Imax: float = 10.0       # armature current limit [A]

    # The five uncertain physical parameters, in the order used everywhere
    UNCERTAIN = ("Ra", "La", "K", "J", "B")

    def scaled(self, **factors: float) -> "PlantParams":
        """Return a copy with selected parameters multiplied by factors,
        e.g. ``p.scaled(Ra=1.2, K=0.8)``."""
        return replace(self, **{k: getattr(self, k) * v for k, v in factors.items()})

    def corner(self, signs, delta: float = 0.2) -> "PlantParams":
        """Corner of the +/-delta box; ``signs`` is a length-5 sequence of -1/+1
        for (Ra, La, K, J, B)."""
        f = {n: 1.0 + delta * s for n, s in zip(self.UNCERTAIN, signs)}
        return self.scaled(**f)

    def as_array(self) -> np.ndarray:
        """Packed vector used by the numba simulator (order fixed!)."""
        return np.array([self.Ra, self.La, self.K, self.J, self.B, self.Vin,
                         self.Lf, self.rL, self.Cf, self.dmax, self.Imax],
                        dtype=np.float64)


# ---------------------------------------------------------------------------
# Wind-to-load map                                        -- Table 1, Sec. 2.3
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindParams:
    Ng: float = 500.0        # gear ratio
    eta: float = 0.85        # gearbox efficiency
    cm: float = 0.42         # pitching-moment coefficient [N m s^2 / m^2]
    a3P: float = 0.15        # 3P modulation amplitude
    Omega: float = 12.0      # rotor speed [rad/s]  -> 3P at 36 rad/s (5.7 Hz)
    Tf: float = 0.01         # Coulomb friction [N m]
    omega_s: float = 2.0     # Coulomb smoothing speed [rad/s]
    Vhub: float = 11.0       # hub wind speed [m/s]
    Iref: float = 0.15       # reference turbulence intensity
    Lk: float = 340.2        # Kaimal length scale [m]
    Vgust: float = 6.49      # EOG gust magnitude [m/s]
    Tgust: float = 10.5      # EOG duration [s]
    f_max: float = 5.0       # upper frequency of turbulence synthesis [Hz]
    anemo_tau: float = 0.2   # anemometer first-order lag [s]

    @property
    def sigma_u(self) -> float:
        """IEC 61400-1 NTM standard deviation: Iref (0.75 Vhub + 5.6)."""
        return self.Iref * (0.75 * self.Vhub + 5.6)

    def as_array(self) -> np.ndarray:
        return np.array([self.Ng, self.eta, self.cm, self.a3P, self.Omega,
                         self.Tf, self.omega_s], dtype=np.float64)


# ---------------------------------------------------------------------------
# Sensors, sampling and solver                            -- Table 1, Sec. 5.1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimParams:
    Ts: float = 1.0e-4       # sampling period [s]
    h: float = 25e-6         # RK4 step [s]  (Ts / h must be an integer)
    n_delay: int = 1         # measurement delay [samples]
    delay_current: bool = True  # apply the same delay to the current channel
    sigma_w: float = 0.1     # speed noise std [rad/s]
    sigma_i: float = 0.05    # current noise std [A]
    sigma_V: float = 0.3     # anemometer noise std [m/s]

    @property
    def substeps(self) -> int:
        return int(round(self.Ts / self.h))


# ---------------------------------------------------------------------------
# H-infinity backbone weights                                   -- Sec. 3.1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HinfParams:
    M: float = 1.5           # high-frequency bound on |S|
    A1: float = 1.0e-3       # low-frequency bound on |S|
    omega_b: float = 174.9   # bandwidth of W1 [rad/s]
    omega_T: float = 2000.0  # corner of W3 [rad/s]
    wu: float = 1.389        # control weight (scaled units)
    # scaling used for the Riccati synthesis (Sec. 3.1)
    u_scale: float = 24.0    # [V]
    y_scale: float = 100.0   # [rad/s]
    t_scale: float = 1.0e-3  # [s]
    fast_pole: float = 1.0e6 # poles faster than this [rad/s] are residualized


# ---------------------------------------------------------------------------
# Legendre-basis load estimator + compensation                -- Sec. 4
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EstimatorParams:
    N: int = 3               # total polynomial degree -> p = (N+1)(N+2)/2
    Vbar: float = 11.0       # wind normalisation centre [m/s]
    dV: float = 8.0          # wind normalisation half-range [m/s]
    wbar: float = 150.0      # speed normalisation [rad/s]
    ell: float = 0.260       # observer gain [N m s / rad]
    Gamma: float = 138.9     # adaptation gain [N m / rad]
    theta_bar: float = 0.6   # projection radius [N m]
    T_bar: float = 0.6       # saturation of the estimate [N m]
    tau_f: float = 1.0e-3    # compensation filter time constant [s] (0 = off)
    r_max: float = 0.0       # optional slew limiter on u_f [V/s] (0 = off)

    @property
    def p(self) -> int:
        return (self.N + 1) * (self.N + 2) // 2


# ---------------------------------------------------------------------------
# Baselines                                                   -- Sec. 5.1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PIParams:
    Kp: float = 0.277        # [V s / rad]
    Ki: float = 19.3         # [V / rad]


@dataclass(frozen=True)
class LADRCParams:
    omega_c: float = 82.1    # controller bandwidth [rad/s]
    omega_o: float = 410.0   # observer bandwidth [rad/s]


# ---------------------------------------------------------------------------
# Tuning protocol                                             -- Sec. 5.1
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TuningParams:
    lam_tv: float = 0.002    # weight of total variation in J = IAE + lam TV
    budget: int = 64         # candidate settings per controller (8 x 8 grid)
    ref_step: float = 30.0   # [rad/s]
    t_ref: float = 0.05      # [s]
    load_step: float = 0.15  # [N m]
    t_load: float = 0.6      # [s]
    t_end: float = 1.2       # [s]


@dataclass(frozen=True)
class Config:
    plant: PlantParams = field(default_factory=PlantParams)
    wind: WindParams = field(default_factory=WindParams)
    sim: SimParams = field(default_factory=SimParams)
    hinf: HinfParams = field(default_factory=HinfParams)
    est: EstimatorParams = field(default_factory=EstimatorParams)
    pi: PIParams = field(default_factory=PIParams)
    ladrc: LADRCParams = field(default_factory=LADRCParams)
    tuning: TuningParams = field(default_factory=TuningParams)

    def to_dict(self) -> dict:
        return {k: asdict(getattr(self, k)) for k in
                ("plant", "wind", "sim", "hinf", "est", "pi", "ladrc", "tuning")}


DEFAULT = Config()
