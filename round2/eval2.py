"""Round-2 evaluation protocol (disjoint from tuning).
Tuning used: step 30 rad/s at 0.05 s, +0.15 N m at 0.6 s, v = 11 m/s, one common noise realisation (seed 101).
Evaluation used here: step 40 rad/s, load at 1.0 s, v = 12 m/s, 20 independent noise realisations (seed 1001),
32 parameter corners, Kaimal/EOG wind realisations (seed 2026) and delay/noise sweeps - none used in tuning.
All metrics are computed on the true speed; the applied averaged converter input u = d*Vin is used for effort.
usage: python3 eval2.py <block> [names...]   blocks: E1 E2 E3 E4 E5 E6
"""
import numpy as np, json, sys, itertools, pickle, os, time, plock
from scipy import stats
import sim, model, metrics as M
from common import cfg, Ts, nominal_P
import build2 as B
PFX = os.environ.get("RES", "res2")

NR = 20
DWOL = 0.15/(cfg["motor"]["B"] + cfg["motor"]["K"]**2/(cfg["motor"]["Ra"] + cfg["converter"]["rL"]))  # 34.60 rad/s
BAND = 0.6           # recovery / settling band [rad/s] on the 5-ms moving-average error
MA = 50              # 5 ms moving average (50 samples of 0.1 ms) used only for the band tests

def tci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return [float(x.mean()) if len(x) else None, None]
    h = stats.t.ppf(0.975, len(x) - 1)*x.std(ddof=1)/np.sqrt(len(x)); return [float(x.mean()), float(h)]
def movavg(x, k=MA):
    c = np.cumsum(np.pad(x, ((0, 0), (k, 0)), mode="edge"), 1); return (c[:, k:] - c[:, :-k])/k

def scen_E1(n, Tsim=2.0, step=40.0, t0=0.1, td=1.0, dT=0.15, v0=12.0):
    Nk = int(round(Tsim/Ts)); t = np.arange(Nk)*Ts
    r = np.tile(np.where(t >= t0, step, 0.0), (n, 1)); ext = np.tile(np.where(t >= td, dT, 0.0), (n, 1))
    return Tsim, r, np.full((n, Nk), v0), ext

def metrics_E1(o, step=40.0, t0=0.1, td=1.0):
    t = o["t"]; w = o["w"]; e = o["r"] - w; ema = movavg(e)
    m1 = (t >= t0) & (t < td); m2 = t >= td; dt = t[1] - t[0]
    tt = t[m1] - t0; ww = w[:, m1]
    def cross(row, lev):
        i = np.where(row >= lev)[0]; return tt[i[0]] if len(i) else np.nan
    Tr = np.array([cross(r_, 0.9*step) - cross(r_, 0.1*step) for r_ in ww])
    OS = 100*np.maximum(ww.max(1) - step, 0)/step
    out1 = np.abs(ema[:, m1]) > BAND
    Tset = np.array([tt[np.where(o_)[0][-1]] if o_.any() else 0.0 for o_ in out1])
    out2 = np.abs(ema[:, m2]) > BAND; t2 = t[m2] - td
    rec = np.array([t2[np.where(o_)[0][-1]] if o_.any() else 0.0 for o_ in out2])
    dip = np.max(np.abs(e[:, m2]), 1)
    IAE1 = np.sum(np.abs(e[:, m1]), 1)*dt; ITAE1 = np.sum(tt*np.abs(e[:, m1]), 1)*dt
    IAE2 = np.sum(np.abs(e[:, m2]), 1)*dt; ITAE2 = np.sum(t2*np.abs(e[:, m2]), 1)*dt
    a = o["acc"]
    return dict(Tr=Tr, OS=OS, Ts=Tset, IAE_step=IAE1, ITAE_step=ITAE1, dip=dip, DRR=20*np.log10(dip/DWOL),
                rec=rec, IAE_dist=IAE2, ITAE_dist=ITAE2, Slew=a["Slew"], Energy=a["Energy"],
                Ipk=np.max(np.abs(o["ia"][:, t >= t0]), 1))

def summarise(per, ref=None):
    s = {k: tci(v) for k, v in per.items()}
    if ref is not None:   # paired differences (proposed minus this controller), same realisations
        s["paired"] = {}
        for k in per:
            d = np.asarray(ref[k]) - np.asarray(per[k]); ok = np.isfinite(d)
            if ok.sum() > 2 and np.std(d[ok]) > 0:
                s["paired"][k] = dict(diff=tci(d[ok]), p=float(stats.ttest_rel(np.asarray(ref[k])[ok], np.asarray(per[k])[ok]).pvalue))
    return s

def save(fname, key, val):
    with open(fname + ".lock", "w") as lk:
        plock.lock(lk)
        cur = json.load(open(fname)) if os.path.exists(fname) else {}
        cur[key] = val; json.dump(cur, open(fname, "w"), indent=1)

# ------------------------------------------------------------------ wind scenario
TW = 12.0; NkW = int(round(TW/Ts)); tW = np.arange(NkW)*Ts
def ref_profile(t):
    kn = [(0, 0), (0.5, 0), (0.8, 60), (3.0, 60), (3.4, -40), (5.5, -40), (5.9, 80), (8.5, 80), (8.8, 0),
          (10.0, 0), (10.3, 50), (12.0, 50)]
    return np.interp(t, [a for a, b in kn], [b for a, b in kn])
def wind(n, seed, t=tW):
    rng = np.random.default_rng(seed); cfgw = dict(cfg); cfgw["wind"] = dict(cfg["wind"], gust_t0=1.0)
    g, Vg = model.eog(t, cfgw); u = model.kaimal_turbulence(t, cfgw, rng, n)
    return cfg["wind"]["Vhub"] + g[None, :] + u

def run_E3(nm, n=NR, store=False):
    v = wind(n, 2026); r = np.tile(ref_profile(tW), (n, 1))
    o = sim.simulate(cfg, B.make(nm, n), r, v, nominal_P(n), TW, seeds=11, noise=True, store_every=10, acc=(0.5, 12.0))
    t = o["t"]; eg = M.err_metrics(t, o["w"], o["r"], 1.0, 11.5)
    per = dict(RMSE=o["acc"]["RMSE"], RMSE_gust=eg["RMSE"], MaxE=eg["MaxE"], Slew=o["acc"]["Slew"],
               Energy=o["acc"]["Energy"], Ipk=np.max(np.abs(o["ia"]), 1), Sat=100*o["sat"].mean(1))
    if nm.startswith("HYB") or nm == "PIDOB":
        est = M.window(t, o["TL"] - o["TLhat"], 1.0, 12.0)[1]; per["TL_est_RMSE"] = np.sqrt(np.mean(est**2, 1))
    return per, ({k: o[k][0] for k in ["w", "r", "u", "ia", "TL", "TLhat"]} | {"t": t, "v": v[0, ::10]} if store else None)

if __name__ == "__main__":
    blk = sys.argv[1]; names = sys.argv[2:] or (B.MAIN + B.ABL)
    t_0 = time.time()
    if blk == "E1":      # nominal step + load step, 20 paired noise realisations
        for nm in names:
            Tsim, r, v, ext = scen_E1(NR)
            o = sim.simulate(cfg, B.make(nm, NR), r, v, nominal_P(NR), Tsim, seeds=1001, noise=True, extra_TL=ext,
                             store_every=1, acc=(0.1, 2.0))
            per = {k: v_.tolist() for k, v_ in metrics_E1(o).items()}
            save(PFX + "_E1.json", nm, per)
            np.savez_compressed(f"traj{PFX[3:]}_E1_{nm}.npz", **{k: o[k][0] for k in ["w", "r", "u", "ia", "TL", "TLhat"]}, t=o["t"])
            print("E1", nm, {k: round(np.nanmean(v_), 4) for k, v_ in per.items()}, round(time.time() - t_0), flush=True)
    if blk == "E2":      # 32 physical-parameter corners (+/-20 %) + nominal, common noise realisation
        corners = np.array(list(itertools.product([0.8, 1.2], repeat=5)) + [[1.0]*5]); n = len(corners)
        for nm in names:
            Tsim, r, v, ext = scen_E1(n)
            o = sim.simulate(cfg, B.make(nm, n), r, v, nominal_P(n, corners), Tsim, seeds=1003, noise=True, extra_TL=ext,
                             store_every=1, acc=(0.1, 2.0), common_noise=True)
            mt = metrics_E1(o); stable = np.all(np.isfinite(o["w"]), 1) & (np.abs(o["w"][:, -1] - 40) < 4)
            per = {k: v_.tolist() for k, v_ in mt.items()}; per["stable"] = stable.tolist(); per["corners"] = corners.tolist()
            save(PFX + "_E2.json", nm, per)
            print("E2", nm, int(stable.sum()), {k: round(float(np.nanmax(v_)), 4) for k, v_ in mt.items()}, round(time.time() - t_0), flush=True)
    if blk == "E3":      # wind-gust Monte Carlo, 20 paired turbulence + noise realisations
        for nm in names:
            per, tr = run_E3(nm, store=True)
            save(PFX + "_E3.json", nm, {k: v_.tolist() for k, v_ in per.items()})
            np.savez_compressed(f"traj{PFX[3:]}_E3_{nm}.npz", **tr)
            print("E3", nm, {k: round(float(np.mean(v_)), 4) for k, v_ in per.items()}, round(time.time() - t_0), flush=True)
    if blk == "E4":      # simultaneous +/-20 % corners and gust, one common turbulence record for every controller
        corners = np.array(list(itertools.product([0.8, 1.2], repeat=5))); n = len(corners)
        v1 = wind(1, 2026); v = np.tile(v1, (n, 1)); r = np.tile(ref_profile(tW), (n, 1))
        for nm in names:
            o = sim.simulate(cfg, B.make(nm, n), r, v, nominal_P(n, corners), TW, seeds=11, noise=True, store_every=10,
                             acc=(0.5, 12.0), common_noise=True)
            eg = M.err_metrics(o["t"], o["w"], o["r"], 1.0, 11.5)
            per = dict(RMSE=o["acc"]["RMSE"].tolist(), RMSE_gust=eg["RMSE"].tolist(), Slew=o["acc"]["Slew"].tolist(),
                       stable=(np.all(np.isfinite(o["w"]), 1)).tolist())
            save(PFX + "_E4.json", nm, per)
            print("E4", nm, max(per["RMSE_gust"]), max(per["Slew"]), round(time.time() - t_0), flush=True)
    if blk == "E5":      # delay (samples of 0.1 ms) x measurement-noise factor, 10 paired realisations each
        nr = 10
        for nm in names:
            row = {}
            for dl in [1, 10, 20, 30, 40, 60]:
                for nf in [1.0, 3.0]:
                    Tsim, r, v, ext = scen_E1(nr)
                    sv = dict(cfg["sensors"]); cfg["sensors"]["sig_w"] = sv["sig_w"]*nf; cfg["sensors"]["sig_i"] = sv["sig_i"]*nf
                    o = sim.simulate(cfg, B.make(nm, nr), r, v, nominal_P(nr), Tsim, seeds=1005, noise=True, delay=dl,
                                     extra_TL=ext, store_every=1, acc=(0.1, 2.0))
                    cfg["sensors"].update(sv)
                    ok = np.all(np.isfinite(o["w"]), 1) & (np.max(np.abs(o["w"][:, o["t"] > 0.6] - 40), 1) < 15)
                    mt = metrics_E1(o) if ok.all() else None
                    row[f"d{dl}_n{nf:g}"] = dict(n_ok=int(ok.sum()), IAE_dist=tci(mt["IAE_dist"]) if mt else None,
                                                  dip=tci(mt["dip"]) if mt else None, Slew=tci(mt["Slew"]) if mt else None,
                                                  IAE_step=tci(mt["IAE_step"]) if mt else None)
            save(PFX + "_E5.json", nm, row)
            print("E5", nm, {k: (v_["n_ok"], v_["dip"] and round(v_["dip"][0], 3)) for k, v_ in row.items()}, round(time.time() - t_0), flush=True)
