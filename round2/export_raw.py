"""Exports the raw trajectories of the uncertainty tests (E2 corners, E4 corners + gust) at 1 ms resolution
(float32) and the turbulence records used for tuning and evaluation, into raw/.
usage: TUNED=tuned2.json RES=res2 python3 export_raw.py NAME...      (writes raw/<RES>_E2_<NAME>.npz, raw/<RES>_E4_<NAME>.npz)
       python3 export_raw.py --wind                                    (writes raw/turbulence_records.npz)"""
import numpy as np, sys, os, itertools, json
import sim, model
from common import cfg, Ts, nominal_P
import build2 as B, eval2 as E
os.makedirs("raw", exist_ok=True); PFX = os.environ.get("RES", "res2")
if sys.argv[1:] == ["--wind"]:
    import tune3
    np.savez_compressed("raw/turbulence_records.npz", t_eval=E.tW.astype(np.float32), V_eval_E3=E.wind(20, 2026).astype(np.float32),
                        V_eval_E4=E.wind(1, 2026).astype(np.float32), V_eval_E6=E.wind(8, 2026).astype(np.float32),
                        t_tuneB=tune3.tB.astype(np.float32), V_tuneB=tune3.VB.astype(np.float32),
                        r_E3=E.ref_profile(E.tW).astype(np.float32), r_tuneB=tune3.RB.astype(np.float32))
    print("wind records written"); sys.exit()
f32 = lambda a: np.asarray(a, np.float32)
for nm in sys.argv[1:]:
    corners = np.array(list(itertools.product([0.8, 1.2], repeat=5)) + [[1.0]*5]); n = len(corners)
    Tsim, r, v, ext = E.scen_E1(n)
    o = sim.simulate(cfg, B.make(nm, n), r, v, nominal_P(n, corners), Tsim, seeds=1003, noise=True, extra_TL=ext,
                     store_every=10, acc=(0.1, 2.0), common_noise=True)
    np.savez_compressed(f"raw/{PFX}_E2_{nm}.npz", t=f32(o["t"]), corners=f32(corners), w=f32(o["w"]), r=f32(o["r"][0]),
                        u=f32(o["u"]), ia=f32(o["ia"]), TL=f32(o["TL"]), TLhat=f32(o["TLhat"]))
    c4 = corners[:32]; v1 = E.wind(1, 2026); v = np.tile(v1, (32, 1)); r = np.tile(E.ref_profile(E.tW), (32, 1))
    o = sim.simulate(cfg, B.make(nm, 32), r, v, nominal_P(32, c4), E.TW, seeds=11, noise=True, store_every=10,
                     acc=(0.5, 12.0), common_noise=True)
    ref = json.load(open(f"{PFX}_E4.json")).get(nm, {}).get("RMSE", o["acc"]["RMSE"])
    assert np.allclose(o["acc"]["RMSE"], ref, rtol=1e-6, equal_nan=True), "E4 rerun does not match archived result"
    np.savez_compressed(f"raw/{PFX}_E4_{nm}.npz", t=f32(o["t"]), corners=f32(c4), w=f32(o["w"]), r=f32(o["r"][0]),
                        u=f32(o["u"]), ia=f32(o["ia"]), TL=f32(o["TL"]), TLhat=f32(o["TLhat"]))
    print(nm, "exported and matches archive", flush=True)
