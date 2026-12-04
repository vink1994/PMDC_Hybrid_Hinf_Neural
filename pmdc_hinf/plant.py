"""Converter-fed PMDC pitch actuator: Eqs. (1)-(6) of the manuscript.

State x = [i_L, v_C, i_a, omega], input u = d * V_in, disturbance T_L,
measured outputs y = [omega, i_a].
"""
from __future__ import annotations

import numpy as np

from .config import PlantParams, WindParams


def state_space(p: PlantParams = PlantParams()):
    """Linear averaged model, Eqs. (4)-(6).  Returns (A, Bu, E, C)."""
    A = np.array([
        [-p.rL / p.Lf, -1.0 / p.Lf, 0.0, 0.0],
        [1.0 / p.Cf, 0.0, -1.0 / p.Cf, 0.0],
        [0.0, 1.0 / p.La, -p.Ra / p.La, -p.K / p.La],
        [0.0, 0.0, p.K / p.J, -p.B / p.J],
    ])
    Bu = np.array([[1.0 / p.Lf], [0.0], [0.0], [0.0]])
    E = np.array([[0.0], [0.0], [0.0], [-1.0 / p.J]])
    C = np.array([[0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, 1.0, 0.0]])
    return A, Bu, E, C


def speed_tf_ss(p: PlantParams = PlantParams()):
    """(A, Bu, C_omega, 0): state-space of G(s) = C_w (sI-A)^-1 Bu."""
    A, Bu, _, C = state_space(p)
    return A, Bu, C[:1, :], np.zeros((1, 1))


def open_loop_poles(p: PlantParams = PlantParams()) -> np.ndarray:
    A, *_ = state_space(p)
    ev = np.linalg.eigvals(A)
    return ev[np.argsort(-ev.real)]


def derivatives(x: np.ndarray, u: float, TL: float, p: PlantParams) -> np.ndarray:
    """Nonlinear averaged model Eqs. (1)-(3) (reference implementation; the
    simulator uses the numba version in :mod:`pmdc_hinf.simulate`)."""
    iL, vC, ia, w = x
    return np.array([
        (u - vC - p.rL * iL) / p.Lf,
        (iL - ia) / p.Cf,
        (vC - p.Ra * ia - p.K * w) / p.La,
        (p.K * ia - p.B * w - TL) / p.J,
    ])


def load_torque(V, psi, omega, w: WindParams = WindParams()):
    """Wind-to-load map, Eq. (7)."""
    aero = w.cm * V ** 2 * (1.0 + w.a3P * np.sin(3.0 * psi)) / (w.Ng * w.eta)
    return aero + w.Tf * np.tanh(omega / w.omega_s)


def open_loop_speed_drop(dT: float, p: PlantParams = PlantParams()) -> float:
    """Steady-state speed drop at constant armature voltage for a load step
    dT (used in the disturbance-rejection ratio; 32.6 rad/s for 0.15 N m)."""
    return dT * p.Ra / (p.K ** 2 + p.Ra * p.B)


def lumped_coefficients(p: PlantParams) -> np.ndarray:
    """a32, a33, a34, a43, a44 of Eq. (5) (Sec. 3.2)."""
    return np.array([1.0 / p.La, -p.Ra / p.La, -p.K / p.La, p.K / p.J, -p.B / p.J])
