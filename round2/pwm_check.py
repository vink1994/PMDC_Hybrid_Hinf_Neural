"""E7: switching-converter check. The averaged converter input d*Vin is replaced by a centre-aligned unipolar
PWM bridge (f_sw = 20 kHz, two carrier periods per 0.1 ms control sample, duty updated once per sample).
Within each carrier period the plant is integrated exactly piecewise (off/on/off, RK4, 4 sub-steps each).
Currents and speed are sampled at the carrier-period start (ripple-mean instant of centre-aligned PWM).
usage: TUNED=tuned2.json RES=res2 python3 pwm_check.py NAME..."""
import numpy as np, sys, os, time, sim, metrics as M
from model import plant_rhs, load_torque
from common import cfg, Ts, nominal_P
import build2 as B, eval2 as E
FSW = 20e3; PER = 1/FSW; NP = int(round(Ts/PER)); NS = 4

def simulate_pwm(ctrl, r, v, P, Tsim, seeds, extra_TL=None, acc=None, store_every=10):
    c, s = cfg["converter"], cfg["sensors"]; n, Nk = r.shape; delay = s["delay_samples"]
    rng = np.random.default_rng(seeds); x = np.zeros((n, 4)); psi = np.zeros(n); Om = cfg["load"]["Omega_rotor"]
    wbuf = [np.zeros(n) for _ in range(delay + 1)]; vmeas = v[:, 0].copy(); u_app = np.zeros(n)
    out = {k: [] for k in ["t", "w", "r", "u", "ia", "iL"]}; A = {"du2": np.zeros(n), "E": np.zeros(n), "e2": np.zeros(n), "cnt": 0}
    u_prev = None; ripple = np.zeros(n)
    def rk(x, q, TL, h):
        k1 = plant_rhs(x, q, TL, P, cfg); k2 = plant_rhs(x + 0.5*h[:, None]*k1, q, TL, P, cfg)
        k3 = plant_rhs(x + 0.5*h[:, None]*k2, q, TL, P, cfg); k4 = plant_rhs(x + h[:, None]*k3, q, TL, P, cfg)
        return x + h[:, None]/6*(k1 + 2*k2 + 2*k3 + k4)
    for k in range(Nk):
        t = k*Ts
        nw = rng.normal(0, s["sig_w"], n); ni = rng.normal(0, s["sig_i"], n); nv = rng.normal(0, s["sig_v"], n)
        wbuf.append(x[:, 3] + nw); w_m = wbuf.pop(0)
        vmeas = vmeas + Ts/s["tau_anemo"]*(v[:, k] - vmeas)
        meas = {"r": r[:, k], "w": w_m, "e": r[:, k] - w_m, "i": x[:, 2] + ni, "v": vmeas + nv, "u_applied": u_app}
        ucmd = ctrl.command(meas)
        lo = cfg["motor"]["K"]*w_m - cfg["motor"]["Ra"]*c["Imax"]; hi = cfg["motor"]["K"]*w_m + cfg["motor"]["Ra"]*c["Imax"]
        vlim = c["dmax"]*c["Vin"]; u_app = np.clip(np.clip(ucmd, lo, hi), -vlim, vlim); sat = np.abs(u_app - ucmd) > 1e-9
        d = u_app/c["Vin"]; meas["u_applied"] = u_app; ctrl.post(meas, sat)
        q_on = np.sign(d); ton = np.abs(d)*PER; toff = (PER - ton)/2; zero = np.zeros(n)
        iLmin = np.full(n, np.inf); iLmax = np.full(n, -np.inf)
        for _ in range(NP):
            TL = load_torque(v[:, k], x[:, 3], psi, cfg)
            if extra_TL is not None: TL = TL + extra_TL[:, k]
            for q, dur in [(zero, toff), (q_on, ton), (zero, toff)]:
                for _ in range(NS): x = rk(x, q, TL, dur/NS)
                iLmin = np.minimum(iLmin, x[:, 0]); iLmax = np.maximum(iLmax, x[:, 0])
            psi = psi + PER*Om
        if acc is not None and acc[0] <= t < acc[1]:
            if u_prev is not None: A["du2"] += ((u_app - u_prev)/Ts)**2
            A["E"] += np.abs(u_app*x[:, 2])*Ts; A["e2"] += (r[:, k] - x[:, 3])**2; A["cnt"] += 1
            ripple = np.maximum(ripple, iLmax - iLmin)
        u_prev = u_app.copy()
        if k % store_every == 0:
            out["t"].append(t); out["w"].append(x[:, 3].copy()); out["r"].append(r[:, k].copy()); out["u"].append(u_app.copy())
            out["ia"].append(x[:, 2].copy()); out["iL"].append(x[:, 0].copy())
    res = {kk: np.array(vv).T if kk != "t" else np.array(vv) for kk, vv in out.items()}
    cn = max(A["cnt"], 2); res["acc"] = dict(Slew=np.sqrt(A["du2"]/(cn - 1)), Energy=A["E"], RMSE=np.sqrt(A["e2"]/cn), ripple=ripple)
    return res

if __name__ == "__main__":
    n = 5; t0 = time.time()
    for nm in sys.argv[1:]:
        Tsim, r, v, ext = E.scen_E1(n)
        o = simulate_pwm(B.make(nm, n), r, v, nominal_P(n), Tsim, seeds=1001, extra_TL=ext, acc=(0.1, 2.0), store_every=1)
        o["ia"] = o["ia"]; m1 = E.metrics_E1(o)
        oa = sim.simulate(cfg, B.make(nm, n), r, v, nominal_P(n), Tsim, seeds=1001, noise=True, extra_TL=ext, store_every=1, acc=(0.1, 2.0))
        ma = E.metrics_E1(oa)
        vw = E.wind(n, 2026); rw = np.tile(E.ref_profile(E.tW), (n, 1))
        ow = simulate_pwm(B.make(nm, n), rw, vw, nominal_P(n), E.TW, seeds=11, acc=(0.5, 12.0))
        oaw = sim.simulate(cfg, B.make(nm, n), rw, vw, nominal_P(n), E.TW, seeds=11, noise=True, store_every=10, acc=(0.5, 12.0))
        g = lambda o_: M.err_metrics(o_["t"], o_["w"], o_["r"], 1.0, 11.5)["RMSE"]
        row = dict(pwm=dict(dip=E.tci(m1["dip"]), IAE_dist=E.tci(m1["IAE_dist"]), IAE_step=E.tci(m1["IAE_step"]),
                            RMSE_gust=E.tci(g(ow)), ripple_iL=E.tci(o["acc"]["ripple"]), stable=bool(np.all(np.isfinite(ow["w"])))),
                   avg=dict(dip=E.tci(ma["dip"]), IAE_dist=E.tci(ma["IAE_dist"]), IAE_step=E.tci(ma["IAE_step"]),
                            RMSE_gust=E.tci(g(oaw))))
        E.save(os.environ.get("RES", "res2") + "_E7.json", nm, row)
        print(nm, {a: {b: (c_[0] if isinstance(c_, list) else c_) for b, c_ in d_.items()} for a, d_ in row.items()}, round(time.time() - t0), flush=True)
