"""Controller design: S/KS/T mixed-sensitivity H-infinity backbone (Sec. 3.1),
its reduction and Tustin discretisation, and the PI / LADRC baselines and the
hybrid loop (Sec. 5.1)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
import control as ct

from .config import Config, DEFAULT, HinfParams, PlantParams
from .plant import speed_tf_ss
from .simulate import Controller, PI, LADRC, HINF, HYBRID, estimator_vector


# ---------------------------------------------------------------------------
# weights, Eq. (10)
# ---------------------------------------------------------------------------
def weights(hp: HinfParams, time_scale: float = 1.0):
    """W1, W2, W3 of Eq. (10).  Frequencies are given in rad/s and converted
    to the scaled time unit when ``time_scale`` != 1 (s' = s * time_scale)."""
    wb = hp.omega_b * time_scale
    wT = hp.omega_T * time_scale
    s = ct.tf("s")
    W1 = (s / hp.M + wb) / (s + wb * hp.A1)
    W2 = ct.tf([hp.wu], [1.0])
    W3 = (s + wT / 1.25) / (0.1 * s + wT)
    return W1, W2, W3


def _scaled_plant(p: PlantParams, hp: HinfParams):
    A, B, Cw, D = speed_tf_ss(p)
    t0 = hp.t_scale
    # states unchanged, time scaled by t0, input by u_scale, output by y_scale
    return ct.ss(A * t0, B * t0 * hp.u_scale, Cw / hp.y_scale, D)


def _unscale_controller(Ks: ct.StateSpace, hp: HinfParams) -> ct.StateSpace:
    t0 = hp.t_scale
    return ct.ss(Ks.A / t0, Ks.B / t0 / hp.y_scale, Ks.C * hp.u_scale,
                 Ks.D * hp.u_scale / hp.y_scale)


@dataclass
class HinfDesign:
    K_full: ct.StateSpace     # minimal continuous controller, physical units
    K_red: ct.StateSpace      # reduced (fast modes residualised) continuous controller
    Kd: ct.StateSpace         # Tustin discretisation of K_red at T_s
    gamma: float
    G: ct.StateSpace          # speed transfer function (physical)

    def margins(self, K=None):
        K = self.K_red if K is None else K
        return loop_margins(self.G * K)

    def as_controller(self) -> Controller:
        d = self.Kd
        return Controller(HINF, Ak=np.asarray(d.A), Bk=np.asarray(d.B),
                          Ck=np.asarray(d.C), Dk=np.asarray(d.D))


def loop_margins(L, wmin=1e-1, wmax=1e5, npts=20000):
    """Gain, phase and delay margins of the loop L(s) = G(s)K(s) from a dense
    frequency grid (python-control's ``stability_margins`` can report a
    spurious crossover near the cancelled converter resonance)."""
    from scipy.optimize import brentq
    w = np.logspace(np.log10(wmin), np.log10(wmax), npts)
    Lw = L.frequency_response(w).fresp.ravel()
    mag, ph = np.abs(Lw), np.unwrap(np.angle(Lw))
    pms, gms = [], []
    f_mag = lambda x: np.abs(L.frequency_response([x]).fresp.ravel()[0]) - 1.0
    for i in np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]:
        wc = brentq(f_mag, w[i], w[i + 1])
        pm = 180.0 + np.rad2deg(np.angle(L.frequency_response([wc]).fresp.ravel()[0]))
        pm = (pm + 180.0) % 360.0 - 180.0
        pms.append((pm, wc))
    wrapped = np.mod(ph + np.pi, 2 * np.pi) - np.pi      # in [-pi, pi)
    for i in np.where(np.diff(np.sign(wrapped)) != 0)[0]:
        if abs(wrapped[i]) > 3.0:                      # sign change through +-180 deg
            gms.append((-20 * np.log10(mag[i]), w[i]))
    pm, wc = min(pms) if pms else (np.inf, np.nan)
    gm = min(gms)[0] if gms else np.inf
    return dict(gain_margin_dB=gm, phase_margin_deg=pm, crossover_rad_s=wc,
                delay_margin_s=np.deg2rad(pm) / wc if pms else np.inf)


def synthesize(cfg: Config = DEFAULT, hp: HinfParams | None = None,
               red_order: int | None = None) -> HinfDesign:
    """Mixed-sensitivity synthesis, Eq. (11), by the two-Riccati
    gamma-iteration (SLICOT SB10AD through python-control/slycot) in scaled
    units, followed by un-scaling, minimal realisation, residualisation of
    the fast modes and Tustin discretisation."""
    hp = cfg.hinf if hp is None else hp
    p = cfg.plant
    Gs = _scaled_plant(p, hp)
    W1, W2, W3 = weights(hp, time_scale=hp.t_scale)
    Ks, _, info = ct.mixsyn(Gs, W1, W2, W3)
    gamma = float(info[0])
    Ks = ct.minreal(ct.ss(Ks), verbose=False)       # well conditioned in scaled units
    K = _unscale_controller(Ks, hp)
    K_red = reduce_controller(K, hp.fast_pole, red_order)
    Kd = ct.sample_system(K_red, cfg.sim.Ts, method="tustin")
    A, B, Cw, D = speed_tf_ss(p)
    return HinfDesign(K, K_red, Kd, gamma, ct.ss(A, B, Cw, D))


def reduce_controller(K: ct.StateSpace, fast_pole: float, order: int | None = None):
    """Order reduction of Sec. 3.1 in modal coordinates:

    * modes that cancel exactly with a controller zero are truncated (exact),
    * modes faster than ``fast_pole`` are residualised (they act as a direct
      feedthrough over the sampling period).

    If ``order`` is given and differs from the result, balanced
    residualisation to that order is used instead."""
    Km, T = ct.canonical_form(K, "modal")
    A, B, Cc, D = (np.asarray(m, float) for m in (Km.A, Km.B, Km.C, Km.D))
    n = A.shape[0]
    z = ct.zeros(K) if hasattr(ct, "zeros") else ct.zero(K)
    # identify 1x1 / 2x2 diagonal blocks
    blocks, i = [], 0
    while i < n:
        tol = 1e-6 * max(1.0, abs(A[i, i]))
        if i + 1 < n and (abs(A[i + 1, i]) > tol or abs(A[i, i + 1]) > tol):
            blocks.append([i, i + 1]); i += 2
        else:
            blocks.append([i]); i += 1
    keep, fast, cancel = [], [], []
    for b in blocks:
        lam = np.linalg.eigvals(A[np.ix_(b, b)])
        if np.all(np.abs(lam) > fast_pole):
            fast += b
        elif z.size and all(np.min(np.abs(z - l)) < 1e-6 * max(1.0, abs(l)) for l in lam):
            cancel += b
        else:
            keep += b
    A11, B1, C1 = A[np.ix_(keep, keep)], B[keep, :], Cc[:, keep]
    Dn = D.copy()
    if fast:
        A22 = A[np.ix_(fast, fast)]
        Dn = D - Cc[:, fast] @ np.linalg.solve(A22, B[fast, :])
    Kr = ct.ss(A11, B1, C1, Dn)
    if order is not None and order != Kr.nstates:
        Kr = ct.balred(Kr, order, method="matchdc")
    return Kr


# ---------------------------------------------------------------------------
# baselines and hybrid
# ---------------------------------------------------------------------------
def pi_controller(Kp: float, Ki: float) -> Controller:
    return Controller(PI, cpar=np.array([Kp, Ki, 0.0]))


def ladrc_b0(p: PlantParams) -> float:
    """b0 = K0 / (J0 Ra0) (Sec. 5.1)."""
    return p.K / (p.J * p.Ra)


def ladrc_controller(omega_c: float, omega_o: float, p: PlantParams = DEFAULT.plant) -> Controller:
    return Controller(LADRC, cpar=np.array([omega_c, omega_o, ladrc_b0(p)]))


def hybrid_controller(design: HinfDesign, est) -> Controller:
    c = design.as_controller()
    c.kind = HYBRID
    c.epar = estimator_vector(est)
    return c


def build_all(cfg: Config = DEFAULT, design: HinfDesign | None = None) -> dict:
    """The four controllers of Sec. 5 with the values of ``cfg``."""
    design = synthesize(cfg) if design is None else design
    return {
        "PI": pi_controller(cfg.pi.Kp, cfg.pi.Ki),
        "LADRC": ladrc_controller(cfg.ladrc.omega_c, cfg.ladrc.omega_o, cfg.plant),
        "Hinf": design.as_controller(),
        "Proposed": hybrid_controller(design, cfg.est),
    }


def with_estimator(cfg: Config, **kw) -> Config:
    return replace(cfg, est=replace(cfg.est, **kw))
