"""Round-3 check: proposed loop with the exact converter-input DC gain (Ra+rL)/K instead of Ra/K.
Same tuning (protocol A), same E1 and E3 scenarios, seeds and realisations as res2_E1/E3."""
import json, numpy as np, sim, eval2 as E, build2 as B
from common import cfg, nominal_P
kex = (cfg["motor"]["Ra"] + cfg["converter"]["rL"])/cfg["motor"]["K"]
out = {"ktau_exact": kex}
for lab, k in [("impl", None), ("exact", kex)]:
    def mk(n):
        c = B.make("HYB", n)
        if k is not None: c.ktau = k
        return c
    Tsim, r, v, ext = E.scen_E1(E.NR)
    o = sim.simulate(cfg, mk(E.NR), r, v, nominal_P(E.NR), Tsim, seeds=1001, noise=True, extra_TL=ext, store_every=1, acc=(0.1, 2.0))
    m = E.metrics_E1(o); out[lab + "_E1"] = {q: float(np.nanmean(m[q])) for q in ["dip", "rec", "IAE_dist", "Ipk", "Slew"]}
    t = o["t"]; ema = E.movavg(o["r"] - o["w"])            # 5 ms moving-average error, as in the recovery metric
    s1 = (t >= 1.02) & (t < 1.05); s2 = (t >= 1.05) & (t < 2.0)
    out[lab + "_E1"]["ma_err_1020_1050ms"] = float(ema[:, s1].mean())          # mean error shortly after the dip
    out[lab + "_E1"]["max_overshoot_after_dip"] = float((-ema[:, s2]).max())   # largest opposite-sign error (band = 0.6 rad/s)
    vv = E.wind(E.NR, 2026); rr = np.tile(E.ref_profile(E.tW), (E.NR, 1))
    o = sim.simulate(cfg, mk(E.NR), rr, vv, nominal_P(E.NR), E.TW, seeds=11, noise=True, store_every=10, acc=(0.5, 12.0))
    eg = E.M.err_metrics(o["t"], o["w"], o["r"], 1.0, 11.5)
    out[lab + "_E3"] = dict(RMSE=float(np.mean(o["acc"]["RMSE"])), RMSE_gust=float(np.mean(eg["RMSE"])), Slew=float(np.mean(o["acc"]["Slew"])))
    print(lab, out[lab + "_E1"], out[lab + "_E3"], flush=True)
json.dump(out, open("res3_ktau.json", "w"), indent=1)
