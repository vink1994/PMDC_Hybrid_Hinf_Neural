"""Sec. 5.3, Table 4 and Fig. 4: the scenario of Sec. 5.2 (no noise) at all
32 corners of the +/-20 % box of (Ra, La, K, J, B)."""
from common import ORDER, LABEL, COLOR, save_json, savefig, write_markdown_table

import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmdc_hinf.config import DEFAULT, PlantParams
from pmdc_hinf.controllers import build_all
from pmdc_hinf.metrics import step_load_metrics
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run

SIGNS = list(itertools.product((-1, 1), repeat=5))


def corner_label(s):
    return ", ".join(f"{n}={1 + 0.2 * v:.1f}" for n, v in zip(PlantParams.UNCERTAIN, s))


def main():
    cfg = DEFAULT
    ctrls = build_all(cfg)
    sc = step_load(cfg, noise=False)
    out, traces = {}, {}
    for k in ORDER:
        nom = step_load_metrics(run(ctrls[k], sc))
        rows, tr = [], []
        for s in SIGNS:
            q = cfg.plant.corner(s)
            r = run(ctrls[k], sc, plant=q)
            m = step_load_metrics(r, plant=cfg.plant)
            m["stable"] = r.stable
            rows.append(m)
            tr.append(r["w"])
        iae = np.array([m["iae_total"] for m in rows])
        dip = np.array([m["dip"] for m in rows])
        os_ = np.array([m["overshoot_pct"] for m in rows])
        out[k] = dict(
            iae_nominal=nom["iae_total"], iae_worst=iae.max(), iae_spread=iae.max() - iae.min(),
            iae_worst_corner=corner_label(SIGNS[int(iae.argmax())]),
            dip_nominal=nom["dip"], dip_worst=dip.max(), overshoot_worst=os_.max(),
            all_stable=all(m["stable"] for m in rows), corners=[dict(corner=corner_label(s), **m)
                                                               for s, m in zip(SIGNS, rows)])
        traces[k] = (run(ctrls[k], sc)["w"], tr)
        print(f"{LABEL[k]:12s} IAE nom {nom['iae_total']:.3f} worst {iae.max():.3f} spread "
              f"{iae.max() - iae.min():.3f} | dip nom {nom['dip']:.2f} worst {dip.max():.2f} | "
              f"OS worst {os_.max():.1f} | stable {out[k]['all_stable']} | worst at {out[k]['iae_worst_corner']}")
    save_json("table4_corners.json", out)
    cols = [("iae_nominal", "IAE nom."), ("iae_worst", "IAE worst"), ("iae_spread", "IAE spread"),
            ("dip_nominal", "Dip nom."), ("dip_worst", "Dip worst"), ("overshoot_worst", "OS worst [%]")]
    write_markdown_table("table4_corners.md", ["Controller"] + [c[1] for c in cols] + ["Worst-IAE corner"],
                         [[LABEL[k]] + [out[k][c[0]] for c in cols] + [out[k]["iae_worst_corner"]] for k in ORDER],
                         "Table 4. Nominal and worst-case metrics over the 32 corners of the +/-20 % box")

    t = sc.t
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
    for a, k in zip(ax.ravel(), ORDER):
        nom, tr = traces[k]
        for w in tr:
            a.plot(t, w, color=COLOR[k], lw=0.5, alpha=0.6)
        a.plot(t, nom, "k", lw=1.2)
        a.set_title(LABEL[k]); a.grid(alpha=0.3)
    for a in ax[1]:
        a.set_xlabel("t [s]")
    for a in ax[:, 0]:
        a.set_ylabel(r"$\omega$ [rad/s]")
    savefig(fig, "fig4_parameter_corners.png")


if __name__ == "__main__":
    main()
