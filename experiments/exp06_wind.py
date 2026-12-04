"""Sec. 5.4, Tables 5-6 and Fig. 5: gust rejection and pitch-rate profile
under IEC EOG + Kaimal turbulence (30 realisations), and gust rejection at
all 32 parameter corners (5 common realisations)."""
from common import ORDER, LABEL, COLOR, QUICK, save_json, savefig, write_markdown_table

import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import build_all
from pmdc_hinf.metrics import tracking_metrics, mean_ci95
from pmdc_hinf.scenarios import gust_rejection, pitch_profile, GUST_WINDOW
from pmdc_hinf.simulate import run

N_MC = 30 if not QUICK else 4
N_CORNER = 5 if not QUICK else 2


def main():
    cfg = DEFAULT
    ctrls = build_all(cfg)
    gust = {k: [] for k in ORDER}
    prof = {k: [] for k in ORDER}
    example = None
    for s in range(N_MC):
        sg, sp = gust_rejection(s, cfg), pitch_profile(s, cfg)
        runs = {}
        for k in ORDER:
            rg = run(ctrls[k], sg)
            runs[k] = rg
            gust[k].append(tracking_metrics(rg, *GUST_WINDOW) | {"stable": rg.stable})
            rp = run(ctrls[k], sp)
            prof[k].append(tracking_metrics(rp) | {"stable": rp.stable})
        if s == 0:
            example = runs
        print(f"  realisation {s + 1}/{N_MC}")

    def summ(lst, key):
        return mean_ci95([m[key] for m in lst])

    t5 = {k: dict(gust_rmse=summ(gust[k], "rmse"), gust_max_e=summ(gust[k], "max_e"),
                  gust_slew=summ(gust[k], "slew_1ms"), gust_slew_fullrate=summ(gust[k], "slew_rms"), gust_energy=summ(gust[k], "energy"),
                  prof_rmse=summ(prof[k], "rmse"), prof_max_e=summ(prof[k], "max_e"),
                  prof_energy=summ(prof[k], "energy"),
                  est_rmse_profile=summ(prof[k], "est_rmse"), est_rmse_gust=summ(gust[k], "est_rmse"),
                  all_stable=all(m["stable"] for m in gust[k] + prof[k]))
          for k in ORDER}
    save_json("table5_wind.json", t5)
    f = lambda mc: f"{mc[0]:.3f} ± {mc[1]:.3f}"
    write_markdown_table(
        "table5_wind.md",
        ["Controller", "Gust RMSE [rad/s]", "Gust max|e| [rad/s]", "Gust slew rms, 1 ms [V/s]",
         "Profile RMSE [rad/s]", "Profile max|e| [rad/s]", "Profile energy [J]"],
        [[LABEL[k], f(t5[k]["gust_rmse"]), f(t5[k]["gust_max_e"]), f(t5[k]["gust_slew"]),
          f(t5[k]["prof_rmse"]), f(t5[k]["prof_max_e"]), f(t5[k]["prof_energy"])] for k in ORDER],
        f"Table 5. Wind scenarios, {N_MC} turbulence realisations: mean ± 95 % CI")
    for k in ORDER:
        print(f"{LABEL[k]:12s} gust RMSE {f(t5[k]['gust_rmse'])}  max {f(t5[k]['gust_max_e'])}  "
              f"slew {f(t5[k]['gust_slew'])} | profile RMSE {f(t5[k]['prof_rmse'])}  "
              f"max {f(t5[k]['prof_max_e'])}  E {f(t5[k]['prof_energy'])}")
    print(f"estimation error rms (profile, proposed): {1e3 * t5['Proposed']['est_rmse_profile'][0]:.2f} mN m")

    # ---------------- Table 6: gusts at the 32 corners ----------------
    t6 = {}
    for k in ORDER:
        per_corner = []
        for signs in itertools.product((-1, 1), repeat=5):
            q = cfg.plant.corner(signs)
            ms = [tracking_metrics(run(ctrls[k], gust_rejection(s, cfg), plant=q), *GUST_WINDOW)
                  for s in range(N_CORNER)]
            per_corner.append(dict(signs=signs, rmse=np.mean([m["rmse"] for m in ms]),
                                   max_e=np.max([m["max_e"] for m in ms]),
                                   slew=np.mean([m["slew_1ms"] for m in ms])))
        nom = [tracking_metrics(run(ctrls[k], gust_rejection(s, cfg)), *GUST_WINDOW) for s in range(N_CORNER)]
        iw = int(np.argmax([c["rmse"] for c in per_corner]))
        t6[k] = dict(rmse_nom=np.mean([m["rmse"] for m in nom]),
                     rmse_worst=per_corner[iw]["rmse"],
                     worst_corner=dict(zip(cfg.plant.UNCERTAIN, [1 + 0.2 * s for s in per_corner[iw]["signs"]])),
                     max_e_worst=max(c["max_e"] for c in per_corner),
                     slew_nom=np.mean([m["slew_1ms"] for m in nom]),
                     slew_worst=max(c["slew"] for c in per_corner))
        print(f"{LABEL[k]:12s} RMSE nom {t6[k]['rmse_nom']:.3f} worst {t6[k]['rmse_worst']:.3f} "
              f"max|e| {t6[k]['max_e_worst']:.2f} slew {t6[k]['slew_nom']:.1f} -> {t6[k]['slew_worst']:.1f} "
              f"worst at {t6[k]['worst_corner']}")
    save_json("table6_wind_corners.json", t6)
    write_markdown_table(
        "table6_wind_corners.md",
        ["Controller", "RMSE nom.", "RMSE worst", "Max|e| worst", "Slew nom. (1 ms)", "Slew worst (1 ms)"],
        [[LABEL[k], t6[k]["rmse_nom"], t6[k]["rmse_worst"], t6[k]["max_e_worst"],
          t6[k]["slew_nom"], t6[k]["slew_worst"]] for k in ORDER],
        f"Table 6. Gust rejection at the 32 corners ({N_CORNER} common realisations per corner)")

    # ---------------- Fig. 5 ----------------
    r0 = example["Proposed"]
    t = r0["t"]
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(t, r0["V"], "k", lw=0.8, label="hub wind V")
    ax[0].plot(t, r0["Vm"], color="0.6", lw=0.4, label="anemometer V_m")
    ax[0].set_ylabel("V [m/s]"); ax[0].legend(); ax[0].set_title("(a) hub wind speed")
    ax[1].plot(t, r0["TL"], "k", lw=0.6, label="true $T_L$")
    ax[1].plot(t, r0["TLhat"], color=COLOR["Proposed"], lw=0.6, label=r"estimate $\hat T_L$")
    ax1b = ax[1].twinx()
    ax1b.plot(t, 1e3 * (r0["TLhat"] - r0["TL"]), color="tab:green", lw=0.3, alpha=0.6)
    ax1b.set_ylabel("error [mN m]", color="tab:green")
    ax[1].set_ylabel("[N m]"); ax[1].legend(loc="upper left"); ax[1].set_title("(b) load torque")
    for k in ORDER:
        r = example[k]
        ax[2].plot(t, r["r"] - r["w"], color=COLOR[k], lw=0.6, label=LABEL[k])
        ax[3].plot(t, r["u"], color=COLOR[k], lw=0.6)
    ax[2].set_ylabel("e [rad/s]"); ax[2].legend(ncol=4); ax[2].set_title("(c) speed error")
    ax[3].set_ylabel("u [V]"); ax[3].set_title("(d) applied voltage"); ax[3].set_xlabel("t [s]")
    for a in ax:
        a.grid(alpha=0.3)
    savefig(fig, "fig5_gust_rejection.png")


if __name__ == "__main__":
    main()
