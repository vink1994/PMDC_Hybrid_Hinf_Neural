import numpy as np
def step_metrics(t, w, r_final, t0, tol=0.02, t_end=None):
    """Settling time (+/-tol band of the step size), overshoot [%], rise time 10-90%."""
    m = (t >= t0) if t_end is None else (t >= t0) & (t < t_end)
    tt, ww = t[m] - t0, w[..., m]
    band = tol*abs(r_final)
    out = np.abs(ww - r_final) > band
    ts = np.array([tt[np.where(o)[0][-1]] if o.any() else 0.0 for o in np.atleast_2d(out)])
    os_ = 100*np.maximum(np.max(np.atleast_2d(ww), 1) - r_final, 0)/abs(r_final)
    def cross(row, lev):
        i = np.where(row >= lev)[0]; return tt[i[0]] if len(i) else np.nan
    tr = np.array([cross(row, 0.9*r_final) - cross(row, 0.1*r_final) for row in np.atleast_2d(ww)])
    return ts, os_, tr

def window(t, x, a, b):
    m = (t >= a) & (t < b); return t[m], x[..., m]

def err_metrics(t, w, r, a, b):
    tt, e = window(t, r - w, a, b); dt = tt[1] - tt[0]
    iae = np.sum(np.abs(e), -1)*dt; itae = np.sum((tt - a)*np.abs(e), -1)*dt
    rmse = np.sqrt(np.mean(e**2, -1)); emax = np.max(np.abs(e), -1)
    return dict(IAE=iae, ITAE=itae, RMSE=rmse, MaxE=emax)

def effort(t, u, ia, a, b, cfg):
    tt, uu = window(t, u, a, b); _, ii = window(t, ia, a, b); dt = tt[1] - tt[0]
    Ein = np.sum(np.abs(uu*ii), -1)*dt                      # electrical input energy [J]
    du = np.sqrt(np.mean(np.diff(uu, axis=-1)**2, -1))/dt   # rms voltage slew [V/s]
    return dict(Energy=Ein, Urms=np.sqrt(np.mean(uu**2, -1)), Slew=du, Ipk=np.max(np.abs(ii), -1))

def recovery(t, w, r, t_d, tol_abs):
    """Time after disturbance onset t_d until |e| stays within tol_abs; max deviation."""
    tt, e = window(t, r - w, t_d, t[-1] + 1)
    out = np.abs(e) > tol_abs
    rec = np.array([tt[np.where(o)[0][-1]] - t_d if o.any() else 0.0 for o in np.atleast_2d(out)])
    return rec, np.max(np.abs(e), -1)
