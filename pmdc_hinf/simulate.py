"""Closed-loop sampled-data simulator (Sec. 5.1).

* nonlinear averaged plant, Eqs. (1)-(3), integrated by RK4 at h = 25 us,
* zero-order hold of the duty cycle over each T_s = 0.1 ms sample,
* wind-to-load map, Eq. (7), with 3P rotational loading,
* Gaussian measurement noise, n_d-sample measurement delay, anemometer lag,
* current-limit window |u - K0 w_m| <= Ra0 Imax and duty limit |d| <= dmax,
* conditional-integration anti-windup for every controller,
* controllers: PI, first-order LADRC, H-infinity backbone, hybrid
  (H-infinity + Legendre estimator + compensation filter / slew limiter).

The inner loop is compiled with numba when it is available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from ._numba import njit
from .config import Config, DEFAULT, PlantParams

# controller codes
PI, LADRC, HINF, HYBRID = 0, 1, 2, 3
NAMES = {PI: "Tuned PI", LADRC: "Tuned LADRC", HINF: "H-inf only", HYBRID: "Proposed"}

# columns of the output array
COLS = ("t", "r", "w", "ia", "iL", "vC", "u", "uH", "uf", "TL", "TLhat", "V", "Vm", "wm")
C = {c: i for i, c in enumerate(COLS)}


# ---------------------------------------------------------------------------
@njit(cache=True)
def _deriv(x, u, Vw, psi, Text, pp, wp, out):
    Ra, La, K, J, B, Vin, Lf, rL, Cf = pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6], pp[7], pp[8]
    Ng, eta, cm, a3P, Tf, ws = wp[0], wp[1], wp[2], wp[3], wp[5], wp[6]
    iL, vC, ia, w = x[0], x[1], x[2], x[3]
    TL = cm * Vw * Vw * (1.0 + a3P * math.sin(3.0 * psi)) / (Ng * eta) + Tf * math.tanh(w / ws) + Text
    out[0] = (u - vC - rL * iL) / Lf
    out[1] = (iL - ia) / Cf
    out[2] = (vC - Ra * ia - K * w) / La
    out[3] = (K * ia - B * w - TL) / J
    return TL


@njit(cache=True)
def _legendre(x, N, P):
    P[0] = 1.0
    if N >= 1:
        P[1] = x
    for n in range(1, N):
        P[n + 1] = ((2.0 * n + 1.0) * x * P[n] - n * P[n - 1]) / (n + 1.0)


@njit(cache=True)
def _sat(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


@njit(cache=True)
def simulate_core(ctype, cpar, Ak, Bk, Ck, Dk, epar, pp, wp, nom,
                  Vtrue, r, Text, nw, ni, nV, n_delay, n_delay_i, Ts, nsub, psi0, anemo_tau):
    """Returns (out[n, 14], stable_flag).  See COLS for the columns."""
    n = r.shape[0]
    out = np.full((n, 14), np.nan)
    h = Ts / nsub
    Ra0, K0, J0, B0 = nom[0], nom[2], nom[3], nom[4]
    Vin, dmax, Imax = pp[5], pp[9], pp[10]
    Omega = wp[4]

    # plant state
    x = np.zeros(4)
    k1 = np.zeros(4); k2 = np.zeros(4); k3 = np.zeros(4); k4 = np.zeros(4); xt = np.zeros(4)
    # controller states
    nk = Ak.shape[0]
    xk = np.zeros(nk)
    xk_new = np.zeros(nk)
    xi = 0.0                     # PI integrator
    z1 = 0.0; z2 = 0.0           # LADRC ESO
    # estimator
    N = int(epar[0])
    Vbar, dV, wbar, ell, Gam = epar[1], epar[2], epar[3], epar[4], epar[5]
    thbar, Tbar, tauf, rmax = epar[6], epar[7], epar[8], epar[9]
    ktau = Ra0 / K0
    p = (N + 1) * (N + 2) // 2
    th = np.zeros(p)
    phi = np.zeros(p)
    P1 = np.zeros(N + 1); P2 = np.zeros(N + 1)
    what = 0.0
    uf = 0.0
    a_f = math.exp(-Ts / tauf) if tauf > 0.0 else 0.0
    Va = Vtrue[0]                # anemometer state
    hist_w = np.zeros(n); hist_i = np.zeros(n); hist_V = np.zeros(n)
    stable = True
    TL = 0.0

    for k in range(n):
        t = k * Ts
        psi = psi0 + Omega * t
        # ---------------- sensors ----------------
        hist_w[k] = x[3]
        hist_i[k] = x[2]
        Va = Va + (1.0 - math.exp(-Ts / anemo_tau)) * (Vtrue[k] - Va)
        hist_V[k] = Va
        kd = k - n_delay
        if kd < 0:
            kd = 0
        ki = k - n_delay_i
        if ki < 0:
            ki = 0
        wm = hist_w[kd] + nw[k]
        iam = hist_i[ki] + ni[k]
        Vm = hist_V[kd] + nV[k]
        e = r[k] - wm

        # ---------------- controllers ----------------
        uH = 0.0
        ufo = 0.0
        TLhat = 0.0
        if ctype == 0:                                   # PI
            uH = cpar[0] * e + xi
        elif ctype == 1:                                 # first-order LADRC
            wc, b0 = cpar[0], cpar[2]
            uH = (wc * (r[k] - z1) - z2) / b0
        else:                                            # H-inf backbone
            s = 0.0
            for i in range(nk):
                s += Ck[0, i] * xk[i]
            uH = s + Dk[0, 0] * e
        if ctype == 3:                                   # Legendre estimator
            xi1 = _sat((Vm - Vbar) / dV, -1.0, 1.0)
            xi2 = _sat(wm / wbar, -1.0, 1.0)
            _legendre(xi1, N, P1)
            _legendre(xi2, N, P2)
            m = 0
            for i in range(N + 1):
                for j in range(N + 1 - i):
                    phi[m] = P1[i] * P2[j]
                    m += 1
            s = 0.0
            for i in range(p):
                s += th[i] * phi[i]
            TLhat = _sat(s, -Tbar, Tbar)
            eps = wm - what
            # observer, Eq. (19), forward Euler
            what = what + Ts / J0 * (K0 * iam - B0 * wm - TLhat + ell * eps)
            # update law, Eq. (20), + ball projection
            nrm = 0.0
            for i in range(p):
                th[i] = th[i] - Ts * Gam * phi[i] * eps
                nrm += th[i] * th[i]
            nrm = math.sqrt(nrm)
            if nrm > thbar:
                for i in range(p):
                    th[i] = th[i] * thbar / nrm
            uc = ktau * TLhat                            # Eq. (21)
            ufn = a_f * uf + (1.0 - a_f) * uc           # Eq. (22), exact discretisation
            if rmax > 0.0:
                ufn = uf + _sat(ufn - uf, -rmax * Ts, rmax * Ts)
            uf = ufn
            ufo = uf

        ucmd = uH + ufo
        # ---------------- limits ----------------
        lo = K0 * wm - Ra0 * Imax
        hi = K0 * wm + Ra0 * Imax
        if lo < -dmax * Vin:
            lo = -dmax * Vin
        if hi > dmax * Vin:
            hi = dmax * Vin
        if lo > hi:                                      # window outside duty range
            lo = hi
        u = _sat(ucmd, lo, hi)
        saturated = u != ucmd
        # conditional integration: freeze integrating states if the error
        # would drive the command further into saturation
        freeze = saturated and (e * (ucmd - u) > 0.0)

        # ---------------- controller state updates ----------------
        if ctype == 0:
            if not freeze:
                xi = xi + cpar[1] * Ts * e
        elif ctype == 1:
            wo, b0 = cpar[1], cpar[2]
            ey = wm - z1
            z1n = z1 + Ts * (z2 + b0 * u + 2.0 * wo * ey)
            z2n = z2 + Ts * (wo * wo * ey)
            # the ESO is driven by the *applied* voltage, which is the
            # conditional-integration form of anti-windup for ADRC
            z1 = z1n
            z2 = z2n
        else:
            if not freeze:
                for i in range(nk):
                    s = Bk[i, 0] * e
                    for j in range(nk):
                        s += Ak[i, j] * xk[j]
                    xk_new[i] = s
                for i in range(nk):
                    xk[i] = xk_new[i]

        # ---------------- plant: RK4 over one sample, ZOH input ----------------
        iL0 = x[0]
        for sub in range(nsub):
            ts = t + sub * h
            ps = psi0 + Omega * ts
            TL = _deriv(x, u, Vtrue[k], ps, Text[k], pp, wp, k1)
            for i in range(4):
                xt[i] = x[i] + 0.5 * h * k1[i]
            _deriv(xt, u, Vtrue[k], ps + 0.5 * h * Omega, Text[k], pp, wp, k2)
            for i in range(4):
                xt[i] = x[i] + 0.5 * h * k2[i]
            _deriv(xt, u, Vtrue[k], ps + 0.5 * h * Omega, Text[k], pp, wp, k3)
            for i in range(4):
                xt[i] = x[i] + h * k3[i]
            _deriv(xt, u, Vtrue[k], ps + h * Omega, Text[k], pp, wp, k4)
            for i in range(4):
                x[i] = x[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            if sub == 0:
                TL0 = TL

        out[k, 0] = t
        out[k, 1] = r[k]
        out[k, 2] = hist_w[k]
        out[k, 3] = hist_i[k]
        out[k, 4] = iL0
        out[k, 5] = x[1]
        out[k, 6] = u
        out[k, 7] = uH
        out[k, 8] = ufo
        out[k, 9] = TL0
        out[k, 10] = TLhat
        out[k, 11] = Vtrue[k]
        out[k, 12] = Vm
        out[k, 13] = wm
        if not (abs(x[3]) < 1e4 and abs(x[2]) < 1e4):
            stable = False
            break
    return out, stable


# ---------------------------------------------------------------------------
# Python front end
# ---------------------------------------------------------------------------
@dataclass
class Controller:
    """Controller description understood by :func:`run`."""
    kind: int
    cpar: np.ndarray = field(default_factory=lambda: np.zeros(3))
    Ak: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    Bk: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    Ck: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    Dk: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    epar: np.ndarray = field(default_factory=lambda: np.zeros(10))

    @property
    def name(self) -> str:
        return NAMES[self.kind]


def estimator_vector(est) -> np.ndarray:
    return np.array([est.N, est.Vbar, est.dV, est.wbar, est.ell, est.Gamma,
                     est.theta_bar, est.T_bar, est.tau_f, est.r_max], dtype=np.float64)


@dataclass
class Scenario:
    """Exogenous signals, sampled at T_s."""
    t: np.ndarray
    r: np.ndarray
    V: np.ndarray
    Text: np.ndarray
    noise: bool = True
    seed: int = 0
    psi0: float = 0.0


def make_scenario(t_end, *, Ts=DEFAULT.sim.Ts, ref=None, V=None, load_steps=(),
                  noise=True, seed=0, psi0=0.0) -> Scenario:
    n = int(round(t_end / Ts))
    t = np.arange(n) * Ts
    r = np.zeros(n) if ref is None else np.asarray(ref(t) if callable(ref) else ref, float)
    Vw = np.full(n, DEFAULT.wind.Vhub) if V is None else np.asarray(V(t) if callable(V) else V, float)
    Text = np.zeros(n)
    for (t0, dT) in load_steps:
        Text[t >= t0] += dT
    return Scenario(t, r, Vw, Text, noise, seed, psi0)


@dataclass
class Result:
    data: np.ndarray
    stable: bool
    name: str

    def __getitem__(self, key):
        return self.data[:, C[key]]


def run(ctrl: Controller, sc: Scenario, plant: PlantParams | None = None,
        cfg: Config = DEFAULT, n_delay: int | None = None,
        noise_scale: float = 1.0, delay_current: bool | None = None) -> Result:
    """Simulate one closed-loop run.  ``plant`` are the true parameters (for
    corner studies); the controllers always use the nominal ``cfg.plant``.
    ``n_delay`` overrides the measurement delay [samples]; it acts on the speed
    and wind channels and, if ``delay_current`` (default
    ``cfg.sim.delay_current``), also on the current channel (otherwise the
    current keeps the one-sample delay of Table 1)."""
    plant = cfg.plant if plant is None else plant
    sp = cfg.sim
    n = sc.r.shape[0]
    rng = np.random.default_rng(sc.seed)
    g = noise_scale if sc.noise else 0.0
    nw = g * sp.sigma_w * rng.standard_normal(n)
    ni = g * sp.sigma_i * rng.standard_normal(n)
    nV = g * sp.sigma_V * rng.standard_normal(n)
    nd = sp.n_delay if n_delay is None else n_delay
    dc = sp.delay_current if delay_current is None else delay_current
    nd_i = nd if dc else sp.n_delay
    out, stable = simulate_core(
        ctrl.kind, np.asarray(ctrl.cpar, float), np.ascontiguousarray(ctrl.Ak, float),
        np.ascontiguousarray(ctrl.Bk, float), np.ascontiguousarray(ctrl.Ck, float),
        np.ascontiguousarray(ctrl.Dk, float), np.asarray(ctrl.epar, float),
        plant.as_array(), cfg.wind.as_array(), cfg.plant.as_array(),
        sc.V, sc.r, sc.Text, nw, ni, nV, int(nd), int(nd_i), sp.Ts, sp.substeps, sc.psi0,
        cfg.wind.anemo_tau)
    return Result(out, bool(stable), ctrl.name)
