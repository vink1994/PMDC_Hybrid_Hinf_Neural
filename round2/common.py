import numpy as np, model
cfg = model.load_cfg(); Ts = cfg["timing"]["Ts"]
PK = ["Ra", "La", "K", "J", "B"]
def nominal_P(n, scale=None):
    P = {k: np.full(n, cfg["motor"][k], dtype=float) for k in PK}
    if scale is not None:
        for j, k in enumerate(PK): P[k] = P[k]*scale[:, j]
    return P
def tuning_scenario(n):
    Tsim = 1.2; Nk = int(round(Tsim/Ts)); t = np.arange(Nk)*Ts
    r = np.tile(np.where(t >= 0.05, 30.0, 0.0), (n, 1))
    ext = np.tile(np.where(t >= 0.6, 0.15, 0.0), (n, 1))
    v = np.full((n, Nk), 11.0)
    return Tsim, t, r, v, ext
def tv(u):  # total variation of the applied voltage
    return np.sum(np.abs(np.diff(u, axis=-1)), -1)
