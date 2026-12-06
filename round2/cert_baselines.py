"""Applies the robust-stability analysis of Section 3 to the linear baseline loops (limits inactive), for a fair
comparison with the certified backbone of the proposed loop.
LTI loops: tuned PI, tuned LADRC, H-inf only, and PI + DOB (its N = 0 estimator is linear while the estimate is
unsaturated and the projection inactive). AO-SMC, LADRC + wind FF and the proposed loop with N = 3 are not LTI.
For each loop: (1) eigenvalue check at the 32 vertices and 2000 random points of the +/-20 % box (necessary condition);
(2) pointwise mixed-mu upper bound on a 600-point grid; (3) if (2) stays below 1, the generalized-KYP band certificate
over [0, inf) as in analysis2.py; (4) physical-box margin.
usage: python3 cert_baselines.py <tuned.json> <tag> NAME...      -> cert_<tag>_<NAME>.json"""
import numpy as np, json, sys, itertools, cvxpy as cp
from scipy.linalg import matrix_balance
import synth
from common import cfg, PK
from model import lin_matrices
from mixedmu_lib import mixed_mu_point
import os
TUN, TAG = sys.argv[1], sys.argv[2]; os.environ["TUNED"] = TUN
import build2
T = build2.T; m = cfg["motor"]; c = cfg["converter"]
H, F, nom, rad, ext = synth.uncertainty_HF(cfg)
Cy = np.array([[0, 0, 0, 1.0], [0, 0, 1.0, 0]])            # measured speed, current

def ctrl_ss(name):
    """continuous LTI controller u = Ck xk + Dk y, xk' = Ak xk + Bk y, y = [w, i_a], r = 0 (e = -w)."""
    if name == "PI":
        Kp, Ki = T["PI"]["Kp"], T["PI"]["Ki"]
        return np.zeros((1, 1)), np.array([[-Ki, 0.0]]), np.array([[1.0]]), np.array([[-Kp, 0.0]])
    if name == "ADRC":
        wc, wo = T["ADRC"]["wc"], T["ADRC"]["wo"]; b0 = m["K"]/(m["J"]*m["Ra"])
        Ak = np.array([[-(wc + 2*wo), 0.0], [-wo**2, 0.0]]); Bk = np.array([[2*wo, 0.0], [wo**2, 0.0]])
        return Ak, Bk, np.array([[-wc/b0, -1/b0]]), np.zeros((1, 2))
    if name in ("HINF", "HYB"):      # HYB: backbone of the proposed loop (cross-check against analysis2.py)
        K = build2.backbone(name); Ak, B_, C_, D_ = map(np.asarray, (K.A, K.B, K.C, K.D))
        return Ak, np.hstack([-B_, np.zeros_like(B_)]), C_, np.hstack([-D_, np.zeros_like(D_)])
    if name == "PIDOB_PI":      # the PI backbone of PI + DOB alone (estimator output treated as a bounded input)
        Kp, Ki = T["PIDOB"]["Kp"], T["PIDOB"]["Ki"]
        return np.zeros((1, 1)), np.array([[-Ki, 0.0]]), np.array([[1.0]]), np.array([[-Kp, 0.0]])
    if name == "PIDOB":
        P_ = T["PIDOB"]; Kp, Ki, G, ell, tf = P_["Kp"], P_["Ki"], P_["Gamma"], P_["ell"], P_["tau_f"]
        kt = m["Ra"]/m["K"]; J, Kk, B = m["J"], m["K"], m["B"]
        # states [xI, w_hat, theta, uf]
        Ak = np.array([[0, 0, 0, 0], [0, -ell/J, -1/J, 0], [0, G, 0, 0], [0, 0, kt/tf, -1/tf]], float)
        Bk = np.array([[-Ki, 0], [(-B + ell)/J, Kk/J], [-G, 0], [0, 0]], float)
        return Ak, Bk, np.array([[1.0, 0, 0, 1.0]]), np.array([[-Kp, 0.0]])
    raise KeyError(name)

def Acl(name, s=None):
    par = dict(zip(PK, [m[k]*(1 if s is None else s[j]) for j, k in enumerate(PK)]))
    A, Bu = lin_matrices(cfg, par["Ra"], par["La"], par["K"], par["J"], par["B"])[:2]
    Bu = np.asarray(Bu).reshape(-1, 1); Ak, Bk, Ck, Dk = ctrl_ss(name)
    return np.block([[A + Bu @ Dk @ Cy, Bu @ Ck], [Bk @ Cy, Ak]])

def scaled(A0, Hc, Fc, S):
    n = A0.shape[0]; Aa = np.block([[A0/S, Hc/S], [Fc, np.zeros((5, 5))]])
    _, (sc, _) = matrix_balance(Aa, permute=False, separate=True)
    Tb, Tbi = np.diag(sc[:n]), np.diag(1/sc[:n]); return Tbi @ (A0/S) @ Tb, Tbi @ (Hc/S), Fc @ Tb
def band(A0, Hc, Fc, w1, w2, beta, kind):
    for S in [1000.0, max(300.0, np.sqrt(max(w1, 1e-3)*(w2 if w2 else w1))), 300.0, 3000.0]:
        A_, H_, F_ = scaled(A0, Hc, Fc, S); a, b = w1/S, (None if w2 is None else w2/S); n = A_.shape[0]
        P = cp.Variable((n, n), hermitian=True); Q = cp.Variable((n, n), hermitian=True); d = cp.Variable(5); g = cp.Variable(5)
        Phi = np.array([[0, 1], [1, 0]], complex)
        Psi = np.array([[-1, 1j*0.5*(a + b)], [-1j*0.5*(a + b), -a*b]]) if kind == "mid" else np.array([[1, 0], [0, -a**2]], complex)
        L = np.vstack([np.hstack([A_, H_]), np.hstack([np.eye(n), np.zeros((n, 5))])])
        W = cp.bmat([[Phi[i, j]*P + Psi[i, j]*Q for j in range(2)] for i in range(2)])
        Cm = np.vstack([np.hstack([F_, np.zeros((5, 5))]), np.hstack([np.zeros((5, n)), np.eye(5)])])
        Pi = cp.bmat([[cp.diag(d), -1j*cp.diag(g)], [1j*cp.diag(g), -beta**2*cp.diag(d)]])
        X = L.conj().T @ W @ L + Cm.conj().T @ Pi @ Cm; X = 0.5*(X + X.H)
        pr = cp.Problem(cp.Minimize(0), [d >= 1, d <= 1e4, Q >> 0, X << -1e-7*np.eye(n + 5)])
        try: pr.solve(solver=cp.CLARABEL)
        except Exception: continue
        if pr.status == "optimal": return True
    return False
def coef_dev(p):
    lo_, hi_ = 1 - p, 1 + p; La, Ra, Kk, J, B = m["La"], m["Ra"], m["K"], m["J"], m["B"]
    return dict(a32=max(abs(1/(La*hi_) - 1/La), abs(1/(La*lo_) - 1/La)), a33=max(abs(Ra*hi_/(La*lo_) - Ra/La), abs(Ra*lo_/(La*hi_) - Ra/La)),
                a34=max(abs(Kk*hi_/(La*lo_) - Kk/La), abs(Kk*lo_/(La*hi_) - Kk/La)), a43=max(abs(Kk*hi_/(J*lo_) - Kk/J), abs(Kk*lo_/(J*hi_) - Kk/J)),
                a44=max(abs(B*hi_/(J*lo_) - B/J), abs(B*lo_/(J*hi_) - B/J)))

for name in sys.argv[3:]:
    out = dict(name=name, tuning=TUN)
    A0 = Acl(name); n = A0.shape[0]; nk = n - 4
    out["nominal_max_re"] = float(np.linalg.eigvals(A0).real.max())
    V = np.array(list(itertools.product([0.8, 1.2], repeat=5))); R = np.random.default_rng(5).uniform(0.8, 1.2, (2000, 5))
    mv = [float(np.linalg.eigvals(Acl(name, s)).real.max()) for s in V]; mr = [float(np.linalg.eigvals(Acl(name, s)).real.max()) for s in R]
    out["vertices_unstable"] = int(np.sum(np.array(mv) >= 0)); out["samples_unstable"] = int(np.sum(np.array(mr) >= 0))
    out["max_re_vertices"] = max(mv); out["max_re_samples"] = max(mr)
    Hc = np.vstack([H, np.zeros((nk, 5))]); Fc = np.hstack([F, np.zeros((5, nk))])
    wg = np.r_[0.0, np.logspace(-2, 6, 599)]
    mug = [mixed_mu_point(Fc @ np.linalg.solve(1j*w*np.eye(n) - A0, Hc)) for w in wg]
    out["grid_peak"] = float(max(mug)); out["grid_w_peak"] = float(wg[int(np.argmax(mug))])
    print(name, TAG, "nominal", round(out["nominal_max_re"], 2), "unstable vertices", out["vertices_unstable"], "samples", out["samples_unstable"],
          "grid mu", round(out["grid_peak"], 3), flush=True)
    if out["nominal_max_re"] < 0 and out["grid_peak"] < 1.0 and out["vertices_unstable"] == 0:
        edges = [0.0] + list(np.logspace(-1, 4, 51)); betas = []; ok = True
        for i in range(len(edges)):
            w1, w2, kind = (edges[i], edges[i+1], "mid") if i < len(edges) - 1 else (edges[-1], None, "high")
            lo, hi, best = 0.0, 1.0, None
            for _ in range(7):
                mid = 0.5*(lo + hi)
                if band(A0, Hc, Fc, w1, w2, mid, kind): hi = mid; best = mid
                else: lo = mid
            if best is None: ok = False; betas.append(None); break
            betas.append(best)
        out["gkyp_covered"] = ok; out["gkyp_beta_max"] = max(b for b in betas if b is not None) if ok else None
        bm = out["gkyp_beta_max"] if ok else None
    else:
        out["gkyp_covered"] = False; out["gkyp_beta_max"] = None; bm = None
    if bm:
        lo, hi = 0.0, 0.95
        for _ in range(40):
            mid = 0.5*(lo + hi); dv = coef_dev(mid)
            if all(dv[k] <= rad[k]/bm for k in dv): lo = mid
            else: hi = mid
        out["certified_physical_variation"] = lo
    else: out["certified_physical_variation"] = None
    print(name, TAG, "certificate", out["gkyp_covered"], out["gkyp_beta_max"], "physical", out["certified_physical_variation"], flush=True)
    json.dump(out, open(f"cert_{TAG}_{name}.json", "w"), indent=1)
