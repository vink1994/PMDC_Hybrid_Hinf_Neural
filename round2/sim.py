"""Batch simulator: averaged buck + PMDC plant (RK4), sampled controller, sensors, limits."""
import numpy as np
from model import plant_rhs, load_torque

def simulate(cfg, ctrl, r, v, P, T, seeds=None, noise=True, delay=None, store_every=10, extra_TL=None, common_noise=False, acc=None):
    """r: (n, Nk) reference [rad/s]; v: (n, Nk) wind speed [m/s]; P: dict of (n,) plant params."""
    c, s, tm = cfg["converter"], cfg["sensors"], cfg["timing"]
    Ts, dt = tm["Ts"], tm["dt"]; nsub = int(round(Ts/dt))
    n, Nk = r.shape
    delay = s["delay_samples"] if delay is None else delay
    rng = np.random.default_rng(0 if seeds is None else seeds)
    x = np.zeros((n, 4)); va = np.full(n, v[:, 0].mean()) if v.ndim == 2 else None
    psi = np.zeros(n); Om = cfg["load"]["Omega_rotor"]
    wbuf = [np.zeros(n) for _ in range(delay + 1)]
    out = {k: [] for k in ["t", "w", "r", "u", "d", "ia", "TL", "TLhat", "sat"]}
    vmeas = v[:, 0].copy(); u_app = np.zeros(n)
    # full-rate (every Ts) accumulators over window acc=(a, b): applied-voltage slew, energy, squared error
    A = {"du2": np.zeros(n), "E": np.zeros(n), "e2": np.zeros(n), "cnt": 0}; u_prev = None
    for k in range(Nk):
        t = k*Ts
        # sensors
        m_ = 1 if common_noise else n
        nw = rng.normal(0, s["sig_w"], m_) if noise else 0.0
        ni = rng.normal(0, s["sig_i"], m_) if noise else 0.0
        nv = rng.normal(0, s["sig_v"], m_) if noise else 0.0
        wbuf.append(x[:, 3] + nw); w_m = wbuf.pop(0)
        vmeas = vmeas + Ts/s["tau_anemo"]*(v[:, k] - vmeas)
        meas = {"r": r[:, k], "w": w_m, "e": r[:, k] - w_m, "i": x[:, 2] + ni, "v": vmeas + nv,
                "u_applied": u_app}
        ucmd = ctrl.command(meas)
        # current-limit voltage window and duty saturation
        lo = cfg["motor"]["K"]*w_m - cfg["motor"]["Ra"]*c["Imax"]
        hi = cfg["motor"]["K"]*w_m + cfg["motor"]["Ra"]*c["Imax"]
        vlim = c["dmax"]*c["Vin"]
        u_app = np.clip(np.clip(ucmd, lo, hi), -vlim, vlim)
        sat = np.abs(u_app - ucmd) > 1e-9
        d = u_app/c["Vin"]
        meas["u_applied"] = u_app
        ctrl.post(meas, sat)
        if acc is not None and acc[0] <= t < acc[1]:
            if u_prev is not None: A["du2"] += ((u_app - u_prev)/Ts)**2
            A["E"] += np.abs(u_app*x[:, 2])*Ts; A["e2"] += (r[:, k] - x[:, 3])**2; A["cnt"] += 1
        u_prev = u_app.copy()
        # plant integration over one sample (ZOH on duty)
        for _ in range(nsub):
            TL = load_torque(v[:, k], x[:, 3], psi, cfg)
            if extra_TL is not None: TL = TL + extra_TL[:, k]
            k1 = plant_rhs(x, d, TL, P, cfg); k2 = plant_rhs(x + 0.5*dt*k1, d, TL, P, cfg)
            k3 = plant_rhs(x + 0.5*dt*k2, d, TL, P, cfg); k4 = plant_rhs(x + dt*k3, d, TL, P, cfg)
            x = x + dt/6*(k1 + 2*k2 + 2*k3 + k4); psi = psi + dt*Om
        if k % store_every == 0:
            out["t"].append(t); out["w"].append(x[:, 3].copy()); out["r"].append(r[:, k].copy())
            out["u"].append(u_app.copy()); out["d"].append(d.copy()); out["ia"].append(x[:, 2].copy())
            out["TL"].append(TL.copy()); out["sat"].append(sat.copy())
            out["TLhat"].append(getattr(ctrl, "TLhat", np.zeros(n)).copy() if hasattr(ctrl, "TLhat") else np.zeros(n))
    res = {k: np.array(vv).T if k != "t" else np.array(vv) for k, vv in out.items()}
    if acc is not None:
        c_ = max(A["cnt"], 2)
        res["acc"] = dict(Slew=np.sqrt(A["du2"]/(c_ - 1)), Energy=A["E"], RMSE=np.sqrt(A["e2"]/c_))
    return res
