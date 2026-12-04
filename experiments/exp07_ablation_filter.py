"""Sec. 5.5, Fig. 6 and Table 7: basis order / adaptation gain study and the
two-objective study of the compensation branch (filter time constant and
optional slew-rate limiter)."""
from common import QUICK, save_json, savefig, write_markdown_table

from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import synthesize, hybrid_controller
from pmdc_hinf.metrics import tracking_metrics, step_load_metrics
from pmdc_hinf.scenarios import pitch_profile, gust_rejection, step_load, GUST_WINDOW
from pmdc_hinf.simulate import run

NR = 5 if not QUICK else 2
ORDERS = (1, 2, 3, 4, 5)
GFAC = (0.25, 0.5, 1.0, 2.0, 4.0)
TAUS = (0.0, 0.5e-3, 1e-3, 2e-3, 5e-3, 10e-3)
RMAX = (0.0, 10.0, 20.0, 40.0, 80.0)
LAMBDAS = (0.1, 0.3, 0.5, 1.0)


def main():
    cfg = DEFAULT
    d = synthesize(cfg)
    base = [tracking_metrics(run(d.as_controller(), pitch_profile(s, cfg)))["rmse"] for s in range(NR)]

    # ---------------- basis order x adaptation gain ----------------
    R = np.zeros((len(ORDERS), len(GFAC))); TV = np.zeros_like(R)
    for i, N in enumerate(ORDERS):
        for j, gf in enumerate(GFAC):
            c = hybrid_controller(d, replace(cfg.est, N=N, Gamma=cfg.est.Gamma * gf))
            ms = [tracking_metrics(run(c, pitch_profile(s, cfg))) for s in range(NR)]
            R[i, j] = np.mean([m["rmse"] for m in ms]); TV[i, j] = np.mean([m["tv"] for m in ms])
        print(f"  N={N}: RMSE " + " ".join(f"{x:.3f}" for x in R[i]) + " | TV " + " ".join(f"{x:.0f}" for x in TV[i]))
    print(f"backbone alone: {np.mean(base):.3f} rad/s;  hybrid range {R.min():.3f} - {R.max():.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for j, gf in enumerate(GFAC):
        ax[0].plot(ORDERS, R[:, j], "o-", label=f"Γ = {gf}Γ*")
        ax[1].plot(ORDERS, TV[:, j], "o-", label=f"Γ = {gf}Γ*")
    ax[0].axhline(np.mean(base), color="k", ls="--", label="H∞ backbone alone")
    ax[0].set_xlabel("basis order N"); ax[0].set_ylabel("speed RMSE [rad/s]"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("basis order N"); ax[1].set_ylabel("voltage total variation [V]")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].set_title("(a) pitch-rate profile, mean of %d realisations" % NR); ax[1].set_title("(b) noise transmission")
    savefig(fig, "fig6_order_gain.png")

    # ---------------- compensation filter / slew limiter ----------------
    designs = []
    for tau in TAUS:
        for rmax in RMAX:
            c = hybrid_controller(d, replace(cfg.est, tau_f=tau, r_max=rmax))
            ms = [tracking_metrics(run(c, gust_rejection(s, cfg)), *GUST_WINDOW) for s in range(NR)]
            sl = step_load_metrics(run(c, step_load(cfg, noise=True, seed=0)))
            designs.append(dict(tau_ms=tau * 1e3, r_max=rmax,
                                rmse=np.mean([m["rmse"] for m in ms]),
                                slew=np.mean([m["slew_1ms"] for m in ms]),
                                dip=sl["dip"], recovery_ms=sl["recovery_ms"]))
    ref = designs[0]                      # unfiltered, unlimited design
    for dsg in designs:
        dsg["J"] = {lam: dsg["rmse"] / ref["rmse"] + lam * dsg["slew"] / ref["slew"] for lam in LAMBDAS}
    best = {lam: min(designs, key=lambda x: x["J"][lam]) for lam in LAMBDAS}
    for lam, b in best.items():
        print(f"  lambda={lam}: best tau_f={b['tau_ms']} ms, r_max={b['r_max']} V/s")
    filt = [x for x in designs if x["r_max"] == 0.0]
    lim = [x for x in designs if x["r_max"] > 0.0]
    dominated = all(any(f["rmse"] <= l["rmse"] and f["slew"] <= l["slew"] and f["dip"] <= l["dip"]
                        for f in filt) for l in lim)
    print(f"  every limiter design dominated by a filter-only design: {dominated}")
    save_json("table7_filter_study.json", dict(designs=designs, best=best, limiter_dominated=dominated,
                                               order_gain=dict(orders=ORDERS, gain_factors=GFAC, rmse=R, tv=TV,
                                                               backbone_rmse=np.mean(base))))
    shown = [x for x in designs if x["r_max"] == 0.0] + [x for x in designs if x["tau_ms"] == 1.0 and x["r_max"] > 0]
    write_markdown_table(
        "table7_filter_study.md",
        ["tau_f [ms]", "r_max [V/s]", "Gust RMSE [rad/s]", "Slew rms 1 ms [V/s]", "Dip [rad/s]",
         "Recovery [ms]", "J (lambda=0.5)"],
        [[x["tau_ms"], "–" if x["r_max"] == 0 else x["r_max"], x["rmse"], x["slew"], x["dip"],
          x["recovery_ms"], x["J"][0.5]] for x in shown],
        f"Table 7. Compensation filter and slew limiter (mean of {NR} gust realisations)")


if __name__ == "__main__":
    main()
