"""Sec. 3.1 and 4.2: H-infinity synthesis, controller poles/zeros, reduction,
Tustin discretisation, loop margins, compensation gains and the L1 gains of
Theorem 1.  Writes results/controller_matrices.npz and results/synthesis.json."""
from common import ROOT, RESULTS, save_json  # noqa: F401  (sets sys.path)

import numpy as np
import control as ct

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import synthesize
from pmdc_hinf.plant import state_space, open_loop_poles, open_loop_speed_drop
from pmdc_hinf.robust import vertices


def loop_tfs(p, K, ktau=0.0, tau_f=0.0):
    """Closed-loop maps from (T_L, u_f, n, r) to e = r - omega for the linear
    loop u = K(r - omega - n) + u_f [+ ideal compensation k_tau F(s) T_L]."""
    A, Bu, E, C = state_space(p)
    P = ct.ss(A, np.hstack([Bu, E]), C[:1, :], np.zeros((1, 2)))   # inputs u, T_L
    Gu, Gt = P[0, 0], P[0, 1]
    S = ct.feedback(ct.ss([], [], [], [[1.0]]), Gu * K)                       # 1/(1+GK)
    F = ct.tf([1.0], [tau_f, 1.0]) if tau_f > 0 else ct.tf([1.0], [1.0])
    G_eT = -(Gt + Gu * ktau * F) * S                          # e = -omega
    G_ec = -Gu * S
    G_er = S
    G_en = Gu * K * S                                         # n enters like -r on omega_m
    return dict(eT=ct.ss(G_eT), ec=ct.ss(G_ec), er=ct.ss(G_er), en=ct.ss(G_en))


def l1_norm(sys, t_end=3.0, n=60001):
    t = np.linspace(0, t_end, n)
    sysm = ct.minreal(sys, verbose=False)
    if np.abs(np.asarray(sysm.D)).max() > 0:
        # feed-through contributes a Dirac of weight |D|
        d = float(np.abs(np.asarray(sysm.D)).max())
        sysm = ct.ss(sysm.A, sysm.B, sysm.C, 0 * sysm.D)
    else:
        d = 0.0
    _, y = ct.impulse_response(sysm, T=t)
    return float(np.trapezoid(np.abs(np.ravel(y)), t) + d)


def main():
    cfg = DEFAULT
    p0 = cfg.plant
    A, Bu, E, C = state_space(p0)
    d = synthesize(cfg)
    Kf, Kr = d.K_full, d.K_red
    poles_f = np.sort_complex(np.linalg.eigvals(Kf.A))
    zeros_f = np.sort_complex(ct.zeros(Kf) if hasattr(ct, "zeros") else ct.zero(Kf))
    w = np.logspace(-1, np.log10(np.pi / cfg.sim.Ts), 2000)
    rf = Kf.frequency_response(w).fresp.ravel()
    rr = Kr.frequency_response(w).fresp.ravel()
    rel = float(np.max(np.abs(rf - rr) / np.abs(rf)))
    m_full, m_red = d.margins(Kf), d.margins(Kr)

    # ---- Sec. 4.2: what an ideal estimate (T_L_hat = T_L) can achieve ----
    ktau = p0.Ra / p0.K
    base = loop_tfs(p0, Kr)
    comp = loop_tfs(p0, Kr, ktau=ktau)
    w3p = 3 * cfg.wind.Omega
    g = lambda s, x: float(np.abs(s.frequency_response([x]).fresp.ravel()[0])) if x > 0 \
        else float(np.abs(ct.dcgain(s)))
    hinf = lambda s: float(np.max(np.abs(s.frequency_response(np.logspace(-2, 5, 4000)).fresp.ravel())))

    # ---- Theorem 1: L1 gains, max over the vertices of Pi ----
    gains = {"g_r": [], "g_T": [], "g_c": [], "g_n": []}
    for q in [p0] + vertices(p0):
        tf = loop_tfs(q, Kr)
        gains["g_r"].append(l1_norm(tf["er"]))
        gains["g_T"].append(l1_norm(tf["eT"]))
        gains["g_c"].append(l1_norm(tf["ec"]))
        gains["g_n"].append(l1_norm(tf["en"]))

    out = dict(
        A=A, Bu=Bu.ravel(), E=E.ravel(), C=C,
        open_loop_poles=open_loop_poles(p0),
        open_loop_speed_drop_0p15=open_loop_speed_drop(0.15, p0),
        steady_load_11ms=cfg.wind.cm * 11 ** 2 / (cfg.wind.Ng * cfg.wind.eta) + cfg.wind.Tf,
        gamma=d.gamma,
        K_full_order=Kf.nstates, K_full_poles=poles_f, K_full_zeros=zeros_f,
        K_full_D=float(np.asarray(Kf.D)[0, 0]),
        K_red_order=Kr.nstates, K_red_feedthrough=float(np.asarray(Kr.D)[0, 0]),
        reduction_max_rel_error_to_nyquist=rel,
        margins_full=m_full, margins_reduced=m_red,
        sec42=dict(
            k_tau=ktau,
            gain_TL_to_e_DC=[g(base["eT"], 0), g(comp["eT"], 0)],
            gain_TL_to_e_3P=[g(base["eT"], w3p), g(comp["eT"], w3p)],
            hinf_G_eT=hinf(base["eT"]), hinf_G_ec=hinf(base["ec"]),
        ),
        theorem1_L1_gains_nominal={k: v[0] for k, v in gains.items()},
        theorem1_L1_gains_max_over_vertices={k: max(v) for k, v in gains.items()},
    )
    np.savez(RESULTS / "controller_matrices.npz",
             K_full_A=Kf.A, K_full_B=Kf.B, K_full_C=Kf.C, K_full_D=Kf.D,
             K_red_A=Kr.A, K_red_B=Kr.B, K_red_C=Kr.C, K_red_D=Kr.D,
             Kd_A=d.Kd.A, Kd_B=d.Kd.B, Kd_C=d.Kd.C, Kd_D=d.Kd.D, Ts=cfg.sim.Ts, gamma=d.gamma)
    print(f"[saved] results/controller_matrices.npz")
    save_json("synthesis.json", out)

    print(f"\ngamma = {d.gamma:.4f} (manuscript 2.229)")
    print("controller poles:", np.array2string(poles_f, precision=4))
    print("controller zeros:", np.array2string(zeros_f, precision=4))
    print(f"reduced order {Kr.nstates}, feedthrough {out['K_red_feedthrough']:.4f} V s/rad, "
          f"max rel. FR error to Nyquist {rel:.2e}")
    print("margins (reduced):", {k: round(v, 4) for k, v in m_red.items()})
    print("Sec 4.2:", out["sec42"])
    print("Theorem 1 gains (max over vertices):", out["theorem1_L1_gains_max_over_vertices"])


if __name__ == "__main__":
    main()
