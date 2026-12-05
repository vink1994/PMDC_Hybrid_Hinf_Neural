"""Round-2 controller factory: every controller uses its matched-budget tuning (tuned2.json)."""
import json, os, hinf, controllers as C
from common import cfg, Ts
T = json.load(open(os.environ.get("TUNED", "tuned2.json")))
_K = {}
def backbone(key):
    if key not in _K:
        K, _ = hinf.safe_design(cfg, wb=T[key]["wb"], w2=T[key]["w2"], wT=2000, timeout=60)
        _K[key] = hinf.implement(K)[0]      # the implemented (reduced) backbone, identical to the certified one
    return _K[key]
def make(name, n, **over):
    if name == "PI":     return C.PIController(T["PI"]["Kp"], T["PI"]["Ki"], Ts, n)
    if name == "ADRC":   return C.ADRCController(T["ADRC"]["wc"], T["ADRC"]["wo"], Ts, n, cfg)
    if name == "ADRCFF": return C.ADRCFF(T["ADRCFF"]["wc"], T["ADRCFF"]["wo"], Ts, n, cfg, tau_f=T["ADRCFF"].get("tau_f", 0.0))
    if name == "AOSMC":  return C.AOSMC(T["AOSMC"]["gamma"], T["AOSMC"]["Ks"], T["AOSMC"]["K4"], Ts, n, cfg, kw=T["AOSMC"]["kw"])
    if name == "PIDOB":  return C.PIDOB(T["PIDOB"]["Kp"], T["PIDOB"]["Ki"], Ts, n, cfg, Gamma=T["PIDOB"]["Gamma"],
                                         ell=T["PIDOB"]["ell"], tau_f=T["PIDOB"]["tau_f"])
    if name == "HINF":   return C.HinfController(backbone("HINF"), Ts, n)
    if name == "HYB_noC": return C.HinfController(backbone("HYB"), Ts, n)      # backbone of the proposed loop, compensation off
    if name == "PILNN":  return C.PIDOB(T["PIDOB"]["Kp"], T["PIDOB"]["Ki"], Ts, n, cfg, Gamma=T["PIDOB"]["Gamma"],
                                         ell=T["PIDOB"]["ell"], tau_f=T["PIDOB"]["tau_f"], N=3, use_wind=True)   # PI + full Legendre estimator
    if name == "PILNN_noW": return C.PIDOB(T["PIDOB"]["Kp"], T["PIDOB"]["Ki"], Ts, n, cfg, Gamma=T["PIDOB"]["Gamma"],
                                         ell=T["PIDOB"]["ell"], tau_f=T["PIDOB"]["tau_f"], N=3, use_wind=False)  # same sensors as PI + DOB
    if name.startswith("HYB"):
        H = T["HYB"]; kw = dict(N=3, Gamma=H["Gamma"], ell=H["ell"], tau_f=H["tau_f"])
        abl = {"HYB": {}, "HYB_noW": dict(use_wind=False), "HYB_noI": dict(use_current=False),
               "HYB_noA": dict(adapt=False), "HYB_N0": dict(N=0), "HYB_N1": dict(N=1), "HYB_N5": dict(N=5)}[name]
        kw.update(abl); kw.update(over)
        c = C.HybridController(backbone("HYB"), Ts, n, cfg, **kw)
        if name == "HYB_noA": c.th[:] = static_map(kw["N"])     # frozen offline nominal-model map, no online law
        return c
    raise KeyError(name)
def static_map(N):
    """Least-squares fit of the Legendre weights to the nominal aerodynamic + friction map over the box."""
    import numpy as np
    L, dr = cfg["load"], cfg["drive"]
    V, W = np.meshgrid(np.linspace(3, 19, 41), np.linspace(-150, 150, 61)); V, W = V.ravel(), W.ravel()
    TL = L["cm"]*V**2/(dr["Ng"]*dr["eta"]) + L["Tf"]*np.tanh(W/L["ws"])
    Phi = C.legendre_basis(np.stack([np.clip((V - 11)/8, -1, 1), np.clip(W/150, -1, 1)], 1), N)
    return np.linalg.lstsq(Phi, TL, rcond=None)[0]
MAIN = ["PI", "ADRC", "HINF", "AOSMC", "PIDOB", "ADRCFF", "HYB"]
ABL = ["HYB_noC", "HYB_noW", "HYB_noI", "HYB_noA", "HYB_N0", "HYB_N1", "HYB_N5"]
PIABL = ["PILNN_noW", "PILNN"]   # Legendre estimator on the PI + DOB backbone (same gains)
LABEL = {"PI": "Tuned PI", "ADRC": "Tuned LADRC", "HINF": "H∞ only", "AOSMC": "AO-SMC [2026]",
         "PIDOB": "PI + DOB", "ADRCFF": "LADRC + wind FF", "HYB": "Proposed H∞ + LNN",
         "HYB_noW": "w/o wind input", "HYB_noI": "w/o current input", "HYB_noA": "w/o adaptation (frozen nominal map)",
         "HYB_N0": "N = 0 (constant)", "HYB_N1": "N = 1 (linear)", "HYB_N5": "N = 5", "HYB_noC": "backbone only (compensation off)", "PILNN": "PI + Legendre estimator (N = 3, wind)", "PILNN_noW": "PI + Legendre estimator (N = 3, no wind)"}
