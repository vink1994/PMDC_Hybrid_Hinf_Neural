"""E6: effort/performance Pareto fronts. Each tuned controller is detuned/sharpened along one aggressiveness
scale s (bandwidth-type gains multiplied by s; H-inf backbones re-synthesised with wb*s) and evaluated on the
wind-gust scenario (8 paired turbulence + noise realisations) and on the load step (8 noise realisations).
usage: TUNED=tuned2.json RES=res2 python3 pareto2.py NAME..."""
import numpy as np, sys, os, time, controllers as C, sim, hinf
from common import cfg, Ts, nominal_P
import build2 as B, eval2 as E
T = B.T; S = [0.5, 0.71, 1.0, 1.41, 2.0]; n = 8
def make(nm, s, k):
    if nm == "PI": return C.PIController(T["PI"]["Kp"]*s, T["PI"]["Ki"]*s, Ts, k)
    if nm == "ADRC": return C.ADRCController(T["ADRC"]["wc"]*s, T["ADRC"]["wo"]*s, Ts, k, cfg)
    if nm == "ADRCFF": return C.ADRCFF(T["ADRCFF"]["wc"]*s, T["ADRCFF"]["wo"]*s, Ts, k, cfg, tau_f=T["ADRCFF"]["tau_f"])
    if nm == "AOSMC": return C.AOSMC(T["AOSMC"]["gamma"], T["AOSMC"]["Ks"]*s, T["AOSMC"]["K4"], Ts, k, cfg, kw=T["AOSMC"]["kw"]*s)
    if nm == "PIDOB": return C.PIDOB(T["PIDOB"]["Kp"]*s, T["PIDOB"]["Ki"]*s, Ts, k, cfg, Gamma=T["PIDOB"]["Gamma"],
                                     ell=T["PIDOB"]["ell"], tau_f=T["PIDOB"]["tau_f"])
    if nm in ("HINF", "HYB"):
        rr = hinf.safe_design(cfg, wb=T[nm]["wb"]*s, w2=T[nm]["w2"], wT=2000, timeout=60)
        if rr is None: return None
        K = hinf.implement(rr[0])[0]
        if nm == "HINF": return C.HinfController(K, Ts, k)
        H = T["HYB"]; return C.HybridController(K, Ts, k, cfg, N=3, Gamma=H["Gamma"], ell=H["ell"], tau_f=H["tau_f"])
t0 = time.time()
for nm in sys.argv[1:]:
    rows = {}
    for s in S:
        c1 = make(nm, s, n)
        if c1 is None: rows[f"{s:g}"] = None; continue
        v = E.wind(n, 2026); r = np.tile(E.ref_profile(E.tW), (n, 1))
        o = sim.simulate(cfg, c1, r, v, nominal_P(n), E.TW, seeds=11, noise=True, store_every=10, acc=(0.5, 12.0))
        eg = E.M.err_metrics(o["t"], o["w"], o["r"], 1.0, 11.5)
        Tsim, r2, v2, ext = E.scen_E1(n)
        o2 = sim.simulate(cfg, make(nm, s, n), r2, v2, nominal_P(n), Tsim, seeds=1001, noise=True, extra_TL=ext,
                          store_every=1, acc=(0.1, 2.0))
        m2 = E.metrics_E1(o2)
        ok = bool(np.all(np.isfinite(o["w"])) and np.all(np.isfinite(o2["w"])))
        rows[f"{s:g}"] = dict(ok=ok, RMSE_gust=E.tci(eg["RMSE"]), Slew_wind=E.tci(o["acc"]["Slew"]),
                             dip=E.tci(m2["dip"]), IAE_dist=E.tci(m2["IAE_dist"]), Slew_step=E.tci(m2["Slew"]))
        print(nm, s, ok, round(rows[f"{s:g}"]["RMSE_gust"][0], 3), round(rows[f"{s:g}"]["Slew_wind"][0], 1),
              round(rows[f"{s:g}"]["dip"][0], 3), round(time.time() - t0), flush=True)
    E.save(os.environ.get("RES", "res2") + "_E6.json", nm, rows)
