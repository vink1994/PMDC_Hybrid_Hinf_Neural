"""Sec. 3.2-3.3, Table 2 and Fig. 2: mixed-mu certificate and Routh-Hurwitz
analysis of the H-infinity backbone over the +/-20 % physical parameter box."""
from common import QUICK, save_json, savefig, write_markdown_table

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import synthesize
from pmdc_hinf import robust as rb


def box_scaling_boundary(p0, K, cpoly, n_rand=1500, lo=0.2, hi=0.99, tol=0.005, seed=1):
    """Largest uniform +/-delta box whose vertices and random samples are all
    Hurwitz (bisection, Sec. 3.3)."""
    rng = np.random.default_rng(seed)

    def ok(delta):
        pts = rb.vertices(p0, delta) + rb.random_samples(p0, n_rand, delta, rng)
        return all(rb.is_hurwitz(cpoly(q)) for q in pts)

    if not ok(lo):
        return np.nan
    if ok(hi):
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def decay_map(p0, K, xname, yname, f=np.linspace(0.1, 4.0, 80)):
    Z = np.zeros((f.size, f.size))
    for i, fy in enumerate(f):
        for j, fx in enumerate(f):
            Z[i, j] = rb.decay_and_damping(p0.scaled(**{xname: fx, yname: fy}), K)[0]
    return f, Z


def main():
    cfg = DEFAULT
    p0 = cfg.plant
    d = synthesize(cfg)
    K = d.K_full                       # order-6 controller -> degree-10 polynomial
    t0 = time.time()

    # ---------------- Sec. 3.2: return channel and mu ----------------
    rho = rb.radii(p0)
    Acl, Hc, Fc = rb.return_channel(p0, K)
    w = np.r_[0.0, np.logspace(-2, 5, 160 if not QUICK else 40)]
    gain, cmu, rmu = rb.mu_sweep(Acl, Hc, Fc, w, verbose=True)
    ip = int(np.argmax(rmu))
    qs_ok, qs_status, qs_worst = rb.quadratic_stability([rb.closed_loop_matrix(q, K) for q in rb.vertices(p0)])
    qs_red = rb.quadratic_stability([rb.closed_loop_matrix(q, d.K_red) for q in rb.vertices(p0)])

    # ---------------- Sec. 3.3: Routh-Hurwitz ----------------
    cpoly = rb.CharPoly(K)
    deg = len(cpoly(p0)) - 1
    V = rb.vertices(p0)
    S = rb.random_samples(p0, 20000 if not QUICK else 2000, rng=np.random.default_rng(0))
    hurwitz = [rb.is_hurwitz(cpoly(q)) for q in V + S]
    dd = [rb.decay_and_damping(q, K) for q in V + S]
    worst_re = -min(x[0] for x in dd)
    min_zeta = min(x[1] for x in dd)
    boundary = box_scaling_boundary(p0, K, cpoly, n_rand=1500 if not QUICK else 200)

    # converter parameters added: 3^7 grid and r_L x (0.5 - 2)
    names7 = ("Ra", "La", "K", "J", "B", "Lf", "Cf")
    import itertools
    grid_ok = all(rb.is_hurwitz(cpoly(p0.scaled(**dict(zip(names7, fs)))))
                  for fs in itertools.product((0.8, 1.0, 1.2), repeat=7))
    rng = np.random.default_rng(3)
    rl_ok = True
    for _ in range(5000 if not QUICK else 500):
        f = dict(zip(names7, rng.uniform(0.8, 1.2, 7)))
        f["rL"] = 2.0 ** rng.uniform(-1, 1)
        rl_ok &= rb.is_hurwitz(cpoly(p0.scaled(**f)))

    # ---------------- Fig. 2 ----------------
    f, Z1 = decay_map(p0, K, "Ra", "K")
    _, Z2 = decay_map(p0, K, "J", "K")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, Z, xl, title in ((ax[0], Z1, "$R_a/R_{a0}$", "(a)"), (ax[1], Z2, "$J/J_0$", "(b)")):
        cs = a.contourf(f, f, np.clip(Z, -50, 60), levels=30, cmap="viridis")
        a.contour(f, f, Z, levels=[0.0], colors="k", linewidths=2)
        a.add_patch(plt.Rectangle((0.8, 0.8), 0.4, 0.4, fill=False, ec="tab:blue", lw=2))
        a.set_xlabel(xl); a.set_ylabel("$K/K_0$"); a.set_title(f"{title} decay rate [1/s]")
        fig.colorbar(cs, ax=a)
    wp = np.where(w > 0, w, 1e-2)
    ax[2].semilogx(wp, gain, label=r"$\bar\sigma(M)$ (unscaled)")
    ax[2].semilogx(wp, cmu, label=r"complex-$\mu$ upper bound")
    ax[2].semilogx(wp, rmu, label=r"mixed-$\mu$ upper bound")
    ax[2].axhline(1.0, color="k", ls="--", lw=1)
    ax[2].set_xlabel(r"$\omega$ [rad/s]"); ax[2].set_title("(c) return channel M(j$\\omega$)")
    ax[2].legend(); ax[2].grid(True, which="both", alpha=0.3)
    savefig(fig, "fig2_robust_stability.png")

    out = dict(
        radii=rho, gamma=d.gamma,
        hinf_M=float(gain.max()), hinf_M_freq=float(w[int(np.argmax(gain))]),
        complex_mu_peak=float(cmu.max()), complex_mu_freq=float(w[int(np.argmax(cmu))]),
        mixed_mu_peak=float(rmu[ip]), mixed_mu_freq=float(w[ip]),
        stability_margin=float(1.0 / rmu[ip]),
        routh_degree=deg, routh_all_hurwitz=bool(all(hurwitz)), n_tested=len(hurwitz),
        worst_max_re=worst_re, min_damping=min_zeta,
        uniform_box_boundary=boundary,
        converter_grid_all_hurwitz=bool(grid_ok), rL_samples_all_hurwitz=bool(rl_ok),
        quadratic_stability_full=dict(feasible=qs_ok, status=qs_status, worst_rel_decay=qs_worst),
        quadratic_stability_reduced=dict(feasible=qs_red[0], status=qs_red[1], worst_rel_decay=qs_red[2]),
        frequency_grid=w, sigma_M=gain, mu_complex=cmu, mu_mixed=rmu,
        runtime_s=time.time() - t0,
    )
    save_json("robust_stability.json", out)
    cert = lambda v: "certified" if v < 1 else "not certified"
    rows = [
        ("Achieved mixed-sensitivity level gamma (nominal)", f"{d.gamma:.3f}"),
        ("Unscaled return-channel gain ||M||inf", f"{gain.max():.2f} ({cert(gain.max())})"),
        ("Complex-mu upper bound", f"{cmu.max():.2f} ({cert(cmu.max())})"),
        ("Mixed (real) mu upper bound, peak", f"{rmu[ip]:.3f} at {w[ip]:.0f} rad/s ({cert(rmu[ip])})"),
        ("Robust stability margin 1/mu", f"{1 / rmu[ip]:.2f}"),
        (f"Routh-Hurwitz, 32 vertices + {len(S)} samples (degree {deg})",
         "all Hurwitz" if all(hurwitz) else "NOT all Hurwitz"),
        ("Worst closed-loop max Re(lambda)", f"{worst_re:.1f} 1/s"),
        ("Smallest damping ratio", f"{min_zeta:.3f}"),
        ("Uniform box scaling at boundary", f"+/-{100 * boundary:.0f} %"),
        ("With Lf, Cf +/-20 % and rL x(0.5-2)", "all Hurwitz" if grid_ok and rl_ok else "NOT all Hurwitz"),
        ("Quadratic stability (common Lyapunov matrix)",
         "feasible" if qs_ok else f"infeasible ({qs_status})"),
    ]
    write_markdown_table("table2_robust_stability.md", ["Test", "Result"], rows,
                         "Table 2. Robust-stability analysis of the H-inf backbone")
    for r in rows:
        print(f"  {r[0]:<60s} {r[1]}")


if __name__ == "__main__":
    main()
