"""Round-2 figures (protocol A results). usage: python3 make_figs2.py [outdir]  (run inside the results folder)"""
import json, sys, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "mathtext.fontset": "dejavuserif",
                     "axes.grid": True, "grid.alpha": 0.3, "axes.linewidth": 0.7, "lines.linewidth": 1.0,
                     "legend.fontsize": 6.5, "legend.framealpha": 0.9})
NAMES = ["PI", "ADRC", "HINF", "AOSMC", "PIDOB", "ADRCFF", "HYB"]
COL = {"PI": "#7f7f7f", "ADRC": "#d62728", "HINF": "#1f77b4", "AOSMC": "#9467bd", "PIDOB": "#ff7f0e", "ADRCFF": "#8c564b", "HYB": "#2ca02c"}
LAB = {"PI": "Tuned PI", "ADRC": "Tuned LADRC", "HINF": "H$_\\infty$ only", "AOSMC": "AO-SMC [2026]", "PIDOB": "PI + DOB",
       "ADRCFF": "LADRC + wind FF", "HYB": "Proposed H$_\\infty$+LNN"}
LS = {"PI": ":", "ADRC": "--", "HINF": "-.", "AOSMC": (0, (3, 1, 1, 1)), "PIDOB": (0, (5, 2)), "ADRCFF": (0, (1, 1)), "HYB": "-"}
LW = {k: (1.5 if k == "HYB" else 0.9) for k in NAMES}
# ---------------- Fig. 2: robust stability
A = json.load(open("res_analysis_poly2_HYB.json")); C2 = json.load(open("res_analysis2_HYB.json"))
fig = plt.figure(figsize=(7.4, 2.5)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.06, 0.32, 1.25], wspace=0.35)
axs = [fig.add_subplot(gs[0, k]) for k in (0, 1)]; cax = fig.add_subplot(gs[0, 2]); ax3 = fig.add_subplot(gs[0, 4])
g = np.array(A["maps"]["grid"])
for ax, (key, xl, ttl) in zip(axs, [("Ra_J", r"$R_a/R_{a0}$", "(a) $R_a$–$J$ plane"), ("K_J", r"$K/K_0$", "(b) $K$–$J$ plane")]):
    Z = np.array(A["maps"]["Z"][key])
    cs = ax.contourf(g, g, -Z, levels=[-50, 0, 5, 10, 15, 20, 25, 30, 40], cmap="RdYlGn", extend="both")
    if (Z >= 0).any(): ax.contour(g, g, Z, levels=[0], colors="k", linewidths=1.3)
    ax.plot([0.8, 1.2, 1.2, 0.8, 0.8], [0.8, 0.8, 1.2, 1.2, 0.8], "b-", lw=1.3)
    ax.set_xlabel(xl); ax.set_ylabel(r"$J/J_0$"); ax.grid(False); ax.set_title(ttl, fontsize=8)
cb = fig.colorbar(cs, cax=cax); cb.set_label(r"decay rate $-\max\,\mathrm{Re}\,\lambda$ [1/s]", fontsize=6.5); cb.ax.tick_params(labelsize=6)
R = A["return_channel"]; ax = ax3
ax.semilogx(R["freq"], R["sv"], "k:", label=r"$\bar\sigma(M)$, unscaled")
ax.semilogx(C2["grid"]["freq"], C2["grid"]["mu"], "g-", lw=0.8, label=r"mixed-$\mu$ bound, 2000-pt grid")
first = True
for b in C2["gkyp"]["bands"]:
    w1 = max(b["w1"], 0.1); w2 = 1e5 if b["w2"] in ("inf", None) else b["w2"]
    ax.plot([w1, w2], [b["beta"], b["beta"]], "m-", lw=1.6, label="GKYP band certificate" if first else None); first = False
ax.axhline(1, color="r", lw=0.8); ax.set_xlabel(r"$\omega$ [rad/s]"); ax.set_title("(c) uncertainty return channel $M(j\\omega)$", fontsize=8)
ax.legend(loc="upper left", fontsize=5.8); ax.set_xlim(1e-1, 1e5); ax.set_ylim(0, 2.0)
fig.savefig(f"{OUT}/fig2_stability.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig. 3: step and load step (first noise realisation)
T = {k: np.load(f"traj2_E1_{k}.npz") for k in NAMES}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.9))
for k in NAMES:
    o = T[k]; t = np.arange(len(o["w"]))*1e-4   # E1 stored at every 0.1 ms sample
    axs[0, 0].plot(t, o["w"], linestyle=LS[k], color=COL[k], lw=LW[k], label=LAB[k])
    axs[0, 1].plot(t, o["w"], linestyle=LS[k], color=COL[k], lw=LW[k])
    axs[1, 0].plot(t, o["u"], linestyle=LS[k], color=COL[k], lw=0.6)
    axs[1, 1].plot(t, o["ia"], linestyle=LS[k], color=COL[k], lw=0.6)
r = T["HYB"]["r"]; t = np.arange(len(r))*1e-4
axs[0, 0].plot(t, r, "k-", lw=0.6, label="Reference"); axs[0, 0].set_xlim(0.05, 0.5); axs[0, 0].set_ylim(-2, 50)
axs[0, 0].set_title("(a) reference step 0→40 rad/s at 0.1 s", fontsize=8)
axs[0, 1].plot(t, r, "k-", lw=0.6); axs[0, 1].set_xlim(0.95, 1.6); axs[0, 1].set_ylim(30, 42); axs[0, 1].axvline(1.0, color="#b86e00", lw=0.8)
axs[0, 1].set_title(r"(b) load step $\Delta T_L$ = 0.15 N·m at 1.0 s", fontsize=8)
axs[1, 0].set_xlim(0.05, 1.6); axs[1, 1].set_xlim(0.05, 1.6)
axs[1, 0].set_title("(c) applied converter input $u=dV_{in}$", fontsize=8); axs[1, 1].set_title("(d) armature current", fontsize=8)
for a in axs.flat: a.set_xlabel("Time [s]")
axs[0, 0].set_ylabel(r"$\omega$ [rad/s]"); axs[0, 1].set_ylabel(r"$\omega$ [rad/s]"); axs[1, 0].set_ylabel(r"$u$ [V]"); axs[1, 1].set_ylabel(r"$i_a$ [A]")
axs[0, 0].legend(loc="lower right", fontsize=5.8, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_step_load.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig. 4: parameter corners (E2 raw trajectories)
E2 = json.load(open("res2_E2.json"))
fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.3), sharey=True)
for ax, k in zip(axs.flat, NAMES):
    c = np.load(f"raw/res2_E2_{k}.npz"); t = c["t"]; st = np.max(np.abs(c["w"][:, t >= 1.7] - 40), 1) < 4
    for j in range(c["w"].shape[0] - 1):
        ax.plot(t, np.clip(c["w"][j], -20, 80), color=COL[k] if st[j] else "k", lw=0.45, alpha=0.5 if st[j] else 0.9)
    ax.plot(t, c["w"][-1], "k-", lw=0.9)
    ax.set_title(f"{LAB[k]} ({int(st.sum())}/33 recovered)", fontsize=7); ax.set_xlabel("Time [s]"); ax.set_ylim(-5, 60)
axs[0, 0].set_ylabel(r"$\omega$ [rad/s]"); axs[1, 0].set_ylabel(r"$\omega$ [rad/s]")
ax = axs[1, 3]; ax.axis("off")
ax.text(0.02, 0.5, "Scenario E1 at the 32 corners\nof the ±20 % box of\n($R_a$, $L_a$, $K$, $J$, $B$);\nblack: nominal;\ndark traces: not recovered\nor unbounded", fontsize=6.8, va="center")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_corners.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig. 5: wind scenario (first realisation)
W = {k: np.load(f"traj2_E3_{k}.npz") for k in NAMES}; t = np.arange(len(W["HYB"]["w"]))*1e-3; V = W["HYB"]["v"]   # E3 stored every 1 ms
fig, axs = plt.subplots(4, 1, figsize=(7.2, 4.9), sharex=True)
axs[0].plot(np.arange(len(V))*1e-3, V, color="#b86e00"); axs[0].set_ylabel(r"$V$ [m/s]")
axs[0].set_title("(a) hub wind speed: IEC EOG at 1 s + Kaimal turbulence (realisation 1 of 20)", fontsize=8)
axs[1].plot(t, W["HYB"]["TL"], color="#f0a030", lw=2.0, label=r"true $T_L$")
axs[1].plot(t, W["HYB"]["TLhat"], color="#14501c", lw=0.6, label=r"estimate $\hat T_L$ (proposed)")
axs[1].set_ylabel(r"$T_L$ [N·m]"); axs[1].legend(loc="upper left", ncol=2); axs[1].set_title("(b) shaft load torque and its estimate", fontsize=8)
for k in NAMES:
    axs[2].plot(t, W[k]["r"] - W[k]["w"], linestyle=LS[k], color=COL[k], lw=0.7, label=LAB[k])
    axs[3].plot(t, W[k]["u"], linestyle=LS[k], color=COL[k], lw=0.6)
axs[2].plot([], [])
axs[2].set_ylabel(r"$e$ [rad/s]"); axs[2].set_ylim(-9, 9); axs[2].legend(loc="upper right", ncol=4, fontsize=5.6)
axs[2].set_title("(c) speed error for the pitch-rate profile (ramps between −40 and 80 rad/s)", fontsize=8)
ax2r = axs[2].twinx(); ax2r.plot(t, W["HYB"]["r"], color="0.75", lw=0.6); ax2r.set_ylabel(r"$r$ [rad/s]", color="0.5", fontsize=7); ax2r.grid(False)
axs[3].set_ylabel(r"$u$ [V]"); axs[3].set_xlabel("Time [s]"); axs[3].set_title("(d) applied converter input", fontsize=8); axs[3].set_xlim(0.5, 12)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_wind.png", dpi=300, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig. 6: Pareto fronts
E6 = json.load(open("res2_E6.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for k in NAMES:
    if k not in E6: continue
    pts = [(float(s), v) for s, v in E6[k].items() if v is not None and v["ok"]]
    pts.sort()
    sl = [v["Slew_wind"][0] for s, v in pts]; rm = [v["RMSE_gust"][0] for s, v in pts]
    sl2 = [v["Slew_step"][0] for s, v in pts]; dp = [v["dip"][0] for s, v in pts]
    axs[0].plot(sl, rm, marker="o", ms=2.5, linestyle=LS[k], color=COL[k], lw=LW[k], label=LAB[k])
    axs[1].plot(sl2, dp, marker="o", ms=2.5, linestyle=LS[k], color=COL[k], lw=LW[k])
    for s, v in pts:
        if s == 1.0:
            axs[0].plot(v["Slew_wind"][0], v["RMSE_gust"][0], "o", ms=6, mfc="none", mec=COL[k], mew=1.3)
            axs[1].plot(v["Slew_step"][0], v["dip"][0], "o", ms=6, mfc="none", mec=COL[k], mew=1.3)
for a in axs: a.set_xscale("log")
axs[0].set_xlabel("rms voltage slew, wind scenario [V/s]"); axs[0].set_ylabel("gust-window RMSE [rad/s]"); axs[0].set_ylim(0, 3.5)
axs[1].set_xlabel("rms voltage slew, step/load scenario [V/s]"); axs[1].set_ylabel("load-step dip [rad/s]"); axs[1].set_ylim(1.5, 11)
axs[0].set_title("(a) gust/ramp tracking versus actuation activity", fontsize=8); axs[1].set_title("(b) load-step dip versus actuation activity", fontsize=8)
axs[0].legend(fontsize=5.6, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_pareto.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("figs done")
