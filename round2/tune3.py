"""PROTOCOL B (representative tuning scenario, defined before running and reported in full alongside A).
Round-2 tuning: identical budget of 160 Latin-hypercube candidates per controller, common noise realization
(seed 101), nominal tuning scenario only (reference + load step). Evaluation scenarios are disjoint."""
import numpy as np, json, sys, hinf, sim, controllers as C, metrics as M
from scipy.stats import qmc
from common import cfg, Ts, nominal_P, tuning_scenario, tv
LAM, BUDGET, SEED = 0.002, 160, 101
def lhs(bounds, seed):
    smp = qmc.LatinHypercube(d=len(bounds), seed=seed).random(BUDGET)
    out = []
    for row in smp:
        out.append([10**(np.log10(lo) + u*(np.log10(hi) - np.log10(lo))) for u, (lo, hi) in zip(row, bounds)])
    return np.array(out)
import model
TB = 4.0; NkB = int(round(TB/Ts)); tB = np.arange(NkB)*Ts
RB = np.interp(tB, [0, 0.1, 0.4, 2.5, 2.8, 4.0], [0, 0, 40, 40, -30, -30])        # ramps + holds
EXTB = np.where(tB >= 1.5, 0.15, 0.0)                                              # load step
_cw = dict(cfg); _cw["wind"] = dict(cfg["wind"])
VB = 11.0 + model.kaimal_turbulence(tB, _cw, np.random.default_rng(7), 1)[0]      # tuning-only turbulence (seed 7)
def evaluate(ctrl, n):
    r = np.tile(RB, (n, 1)); v = np.tile(VB, (n, 1)); ext = np.tile(EXTB, (n, 1))
    o = sim.simulate(cfg, ctrl, r, v, nominal_P(n), TB, seeds=SEED, extra_TL=ext, store_every=1, common_noise=True)
    e = M.err_metrics(o["t"], o["w"], o["r"], 0.1, TB)["IAE"]; J = e + LAM*tv(o["u"])
    J = np.where(np.isfinite(J) & (np.abs(o["w"][:, -1] + 30) < 5), J, np.inf)
    return J, e
m = cfg["motor"]; taum = m["J"]*m["Ra"]/m["K"]**2
res = {"budget": BUDGET, "lambda": LAM, "noise_seed": SEED, "sampling": "Latin hypercube, log-uniform"}
which = (sys.argv[1:] or ["PI", "ADRC", "AOSMC", "ADRCFF", "PIDOB", "HINF", "HYB"]) if __name__ == "__main__" else []
try: res.update(json.load(open("tuned3.json")))
except Exception: pass
def store(name, X, keys, J, e, extra=None):
    k = int(np.argmin(J)); d = {kk: float(X[k, i]) for i, kk in enumerate(keys)}
    d.update(J=float(J[k]), IAE=float(e[k]), n_feasible=int(np.isfinite(J).sum()), candidates=[[float(x) for x in X[i]] + [float(J[i])] for i in range(len(J))])
    if extra: d.update(extra(k))
    print(name, {a: b for a, b in d.items() if a != "candidates"}, flush=True)
    import plock
    with open("tuned3.lock", "w") as lk:
        plock.lock(lk)
        try: cur = json.load(open("tuned3.json"))
        except Exception: cur = {kk: vv for kk, vv in res.items() if not isinstance(vv, dict)}
        cur[name] = d; json.dump(cur, open("tuned3.json", "w"), indent=1)
if "PI" in which:
    X = lhs([(0.02, 2.0), (1.0, 1000.0)], 1); n = len(X)
    J, e = evaluate(C.PIController(X[:, 0], X[:, 1], Ts, n), n); store("PI", X, ["Kp", "Ki"], J, e)
if "ADRC" in which:
    X = lhs([(10.0, 400.0), (2.0, 12.0)], 2); n = len(X)
    J, e = evaluate(C.ADRCController(X[:, 0], X[:, 0]*X[:, 1], Ts, n, cfg), n)
    store("ADRC", X, ["wc", "wo_ratio"], J, e, lambda k: {"wo": float(X[k, 0]*X[k, 1])})
if "AOSMC" in which:
    X = lhs([(1.0, 3000.0), (0.1, 30.0), (0.3, 10.0), (5.0, 400.0)], 3); n = len(X)
    J, e = evaluate(C.AOSMC(X[:, 0], X[:, 1], X[:, 2]*5/taum, Ts, n, cfg, kw=X[:, 3]), n)
    store("AOSMC", X, ["gamma", "Ks", "K4_factor", "kw"], J, e, lambda k: {"K4": float(X[k, 2]*5/taum)})
if "ADRCFF" in which:
    X = lhs([(10.0, 400.0), (2.0, 12.0), (1e-4, 1e-2)], 4); n = len(X)
    J, e = evaluate(C.ADRCFF(X[:, 0], X[:, 0]*X[:, 1], Ts, n, cfg, tau_f=X[:, 2]), n)
    store("ADRCFF", X, ["wc", "wo_ratio", "tau_f"], J, e, lambda k: {"wo": float(X[k, 0]*X[k, 1])})
if "PIDOB" in which:
    X = lhs([(0.02, 2.0), (1.0, 1000.0), (1.0, 316.0), (0.02, 0.4), (1e-4, 1e-2)], 5); n = len(X)
    J, e = evaluate(C.PIDOB(X[:, 0], X[:, 1], Ts, n, cfg, Gamma=X[:, 2], ell=X[:, 3], tau_f=X[:, 4]), n)
    store("PIDOB", X, ["Kp", "Ki", "Gamma", "ell", "tau_f"], J, e)
def designs(X):
    Ks, ok = [], []
    for i, (wb, w2) in enumerate(X[:, :2]):
        rr = hinf.safe_design(cfg, wb=wb, w2=w2, wT=2000, timeout=10)
        good = rr is not None and np.linalg.eigvals(hinf.loop_maps(cfg, rr[0])[1]).real.max() < 0
        Ks.append(hinf.implement(rr[0])[0] if good else None); ok.append((rr[1] if good else np.nan))
    return Ks, ok
def evaluate_K(X, Ks, mk):
    idx = [i for i, K in enumerate(Ks) if K is not None]; J = np.full(len(X), np.inf); e = np.full(len(X), np.nan)
    Jg, eg = evaluate(mk([Ks[i] for i in idx], X[idx], len(idx)), len(idx)); J[idx] = Jg; e[idx] = eg
    return J, e
if "HINF" in which:
    X = lhs([(5.0, 316.0), (0.01, 3.16)], 6); Ks, g = designs(X)
    J, e = evaluate_K(X, Ks, lambda K, Xs, n: C.HinfController(K, Ts, n))
    store("HINF", X, ["wb", "w2"], J, e, lambda k: {"gamma": float(g[k])})
if "HYB" in which:
    X = lhs([(5.0, 316.0), (0.01, 3.16), (1.0, 316.0), (0.02, 0.4), (1e-4, 1e-2)], 7); Ks, g = designs(X)
    J, e = evaluate_K(X, Ks, lambda K, Xs, n: C.HybridController(K, Ts, n, cfg, N=3, Gamma=Xs[:, 2], ell=Xs[:, 3], tau_f=Xs[:, 4]))
    store("HYB", X, ["wb", "w2", "Gamma", "ell", "tau_f"], J, e, lambda k: {"gamma": float(g[k]), "N": 3})
