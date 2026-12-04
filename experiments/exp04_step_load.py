"""Sec. 5.2, Table 3 and Fig. 3: reference step and load step at nominal
parameters (metrics with measurement noise, figure noise-free)."""
from common import ORDER, LABEL, COLOR, save_json, savefig, write_markdown_table

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import build_all
from pmdc_hinf.metrics import step_load_metrics
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run


def main():
    cfg = DEFAULT
    ctrls = build_all(cfg)
    noisy, clean = step_load(cfg, noise=True, seed=0), step_load(cfg, noise=False)
    table, runs = {}, {}
    for k in ORDER:
        table[k] = step_load_metrics(run(ctrls[k], noisy))
        runs[k] = run(ctrls[k], clean)
    save_json("table3_step_load.json", table)
    cols = [("overshoot_pct", "Overshoot [%]"), ("rise_ms", "Rise [ms]"), ("iae_step", "IAE step [rad]"),
            ("dip", "Dip [rad/s]"), ("recovery_ms", "Recovery [ms]"), ("drr_db", "DRR [dB]"),
            ("iae_load", "IAE load [rad]"), ("energy", "Energy [J]"), ("slew_rms", "Slew rms [V/s]"),
            ("settle_ms", "Settling [ms]"), ("ia_peak", "Peak ia [A]")]
    write_markdown_table("table3_step_load.md", ["Controller"] + [c[1] for c in cols],
                         [[LABEL[k]] + [table[k][c[0]] for c in cols] for k in ORDER],
                         "Table 3. Reference-step and load-step metrics, nominal parameters, with noise")
    for k in ORDER:
        print(f"{LABEL[k]:12s} " + "  ".join(f"{c[0]}={table[k][c[0]]:.3f}" for c in cols))

    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    for k in ORDER:
        r = runs[k]
        t = r["t"]
        ax[0, 0].plot(t, r["w"], color=COLOR[k], label=LABEL[k])
        m = t >= 0.55
        ax[0, 1].plot(t[m], r["w"][m], color=COLOR[k])
        ax[1, 0].plot(t, r["u"], color=COLOR[k])
        ax[1, 1].plot(t, r["ia"], color=COLOR[k])
    ax[0, 0].plot(t, runs["PI"]["r"], "k--", lw=1, label="reference")
    ax[0, 0].set_xlim(0, 0.6); ax[0, 0].set_title("(a) reference step"); ax[0, 0].legend()
    ax[0, 1].set_title("(b) 0.15 N m load step at 0.6 s")
    ax[1, 0].set_title("(c) armature voltage u [V]"); ax[1, 1].set_title("(d) armature current [A]")
    for a in ax.ravel():
        a.grid(alpha=0.3); a.set_xlabel("t [s]")
    ax[0, 0].set_ylabel(r"$\omega$ [rad/s]"); ax[0, 1].set_ylabel(r"$\omega$ [rad/s]")
    savefig(fig, "fig3_step_load.png")


if __name__ == "__main__":
    main()
