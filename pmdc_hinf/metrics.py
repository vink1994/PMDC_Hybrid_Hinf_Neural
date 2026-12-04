"""Performance metrics of Sec. 5.1."""
from __future__ import annotations

import numpy as np

from .config import DEFAULT
from .plant import open_loop_speed_drop
from .simulate import Result


def _win(t, a, b):
    return (t >= a) & (t < b)


def settle_time(t, err, band, t0, t1):
    """Time after t0 from which |err| stays inside ``band`` until t1."""
    m = _win(t, t0, t1)
    tt, ee = t[m], np.abs(err[m])
    out = np.where(ee > band)[0]
    if out.size == 0:
        return 0.0
    if out[-1] == ee.size - 1:
        return np.nan
    return tt[out[-1] + 1] - t0


def step_load_metrics(res: Result, *, ref_step=30.0, t_ref=0.05, load_step=0.15,
                      t_load=0.6, t_end=None, band_frac=0.02, plant=DEFAULT.plant):
    """Reference-step and load-step metrics of Table 3."""
    t, w, r, u = res["t"], res["w"], res["r"], res["u"]
    Ts = t[1] - t[0]
    t_end = t[-1] + Ts if t_end is None else t_end
    e = r - w
    band = band_frac * ref_step
    ms = _win(t, t_ref, t_load)
    ml = _win(t, t_load, t_end)
    ws = w[ms]
    os_ = max(0.0, (ws.max() - ref_step) / ref_step * 100.0)
    i10 = np.argmax(ws >= 0.1 * ref_step)
    i90 = np.argmax(ws >= 0.9 * ref_step)
    rise = (i90 - i10) * Ts
    dip = float(np.max(e[ml]))
    dw_ol = open_loop_speed_drop(load_step, plant)
    du = np.diff(u)
    dul = np.diff(u[ml])          # slew over the load window (excludes the
    return dict(                  # large-signal reference-step transient)
        overshoot_pct=os_,
        rise_ms=rise * 1e3,
        settle_ms=settle_time(t, e, band, t_ref, t_load) * 1e3,
        iae_step=float(np.sum(np.abs(e[ms])) * Ts),
        dip=dip,
        recovery_ms=settle_time(t, e, band, t_load, t_end) * 1e3,
        drr_db=20.0 * np.log10(dip / dw_ol),
        iae_load=float(np.sum(np.abs(e[ml])) * Ts),
        iae_total=float(np.sum(np.abs(e[_win(t, t_ref, t_end)])) * Ts),
        energy=float(np.sum(u * res["iL"]) * Ts),
        slew_rms=float(np.sqrt(np.mean((dul / Ts) ** 2))),
        tv=float(np.sum(np.abs(du))),
        ia_peak=float(np.max(np.abs(res["ia"]))),
    )


def tracking_metrics(res: Result, t0=0.0, t1=None):
    """RMSE, max |e|, rms slew, energy over [t0, t1) (wind scenarios)."""
    t, w, r, u = res["t"], res["w"], res["r"], res["u"]
    Ts = t[1] - t[0]
    t1 = t[-1] + Ts if t1 is None else t1
    m = _win(t, t0, t1)
    e = (r - w)[m]
    du = np.diff(u[m])
    est = res["TLhat"][m] - res["TL"][m]
    # slew of the 1 ms block-averaged voltage (insensitive to the per-sample
    # noise component passed by the controller feedthrough)
    nb = int(round(1e-3 / Ts))
    ub = u[m][: (m.sum() // nb) * nb].reshape(-1, nb).mean(1)
    return dict(
        slew_1ms=float(np.sqrt(np.mean((np.diff(ub) / (nb * Ts)) ** 2))),
        rmse=float(np.sqrt(np.mean(e ** 2))),
        max_e=float(np.max(np.abs(e))),
        slew_rms=float(np.sqrt(np.mean((du / Ts) ** 2))),
        tv=float(np.sum(np.abs(du))),
        energy=float(np.sum(u[m] * res["iL"][m]) * Ts),
        est_rmse=float(np.sqrt(np.mean(est ** 2))),
    )


def tuning_cost(res: Result, lam=DEFAULT.tuning.lam_tv, t_ref=DEFAULT.tuning.t_ref):
    """J = IAE + lambda TV(u) (Sec. 5.1)."""
    if not res.stable or not np.all(np.isfinite(res["w"])):
        return np.inf
    t, w, r, u = res["t"], res["w"], res["r"], res["u"]
    Ts = t[1] - t[0]
    m = t >= t_ref
    return float(np.sum(np.abs((r - w)[m])) * Ts + lam * np.sum(np.abs(np.diff(u))))


def mean_ci95(x):
    """Mean and half-width of the 95 % confidence interval (Student t)."""
    from scipy import stats
    x = np.asarray(x, float)
    n = x.size
    if n < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
