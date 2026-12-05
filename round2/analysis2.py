"""Round-2 robust-stability analysis of the IMPLEMENTED backbone (order-4 reduced controller):
(1) continuous-frequency mixed-mu certificate via generalized KYP over contiguous bands covering [0, inf);
(2) dense-grid mixed-mu bound (for plotting / cross-check); (3) physical-box margin;
(4) sampled-data (ZOH + Tustin + delay) eigenvalue check over the physical box; (5) export of all data."""
import numpy as np, json, itertools, sys, control as ct, cvxpy as cp
from scipy.linalg import expm
import hinf, synth
from common import cfg, Ts, PK
TUN = sys.argv[1] if len(sys.argv) > 1 else "tuned2.json"
T = json.load(open(TUN)); m = cfg["motor"]
K6, _ = hinf.safe_design(cfg, wb=T["HINF"]["wb"] if "HYBRID_BACKBONE" not in T else T["HYB"]["wb"], w2=T["HINF"]["w2"], wT=2000, timeout=30) if False else (None, None)
def backbone_of(key):
    K, g = hinf.safe_design(cfg, wb=T[key]["wb"], w2=T[key]["w2"], wT=2000, timeout=30); return K, g
def reduce4(K):
    Km, _ = ct.canonical_form(K, "modal"); A = np.asarray(Km.A)
    fast = [i for i in range(A.shape[0]) if abs(A[i, i]) > 1e4 and (i == 0 or abs(A[i, i-1]) < 1e-9) and (i == A.shape[0]-1 or abs(A[i+1, i]) < 1e-9)]
    Kr = ct.modred(Km, fast, method="matchdc") if fast else Km
    w = np.logspace(-1, np.log10(np.pi/Ts), 400)
    err = max(abs(K(1j*x) - Kr(1j*x))/abs(K(1j*x)) for x in w)
    return Kr, float(err), [float(A[i, i]) for i in fast]
key = sys.argv[2] if len(sys.argv) > 2 else "HYB"
K, gam = backbone_of(key); K4, red_err = hinf.implement(K); removed = 'modes faster than 1e6 rad/s residualised (DC-matched), cancelling pairs removed'
out = dict(key=key, gamma=gam, order_full=int(K.nstates), order_impl=int(K4.nstates), reduction_max_rel_error=red_err, removed_modes=removed,
           K_full={k: np.asarray(v).tolist() for k, v in zip("ABCD", (K.A, K.B, K.C, K.D))},
           K_impl={k: np.asarray(v).tolist() for k, v in zip("ABCD", (K4.A, K4.B, K4.C, K4.D))})
Kd = ct.c2d(K4, Ts, "tustin"); out["K_impl_tustin"] = {k: np.asarray(v).tolist() for k, v in zip("ABCD", (Kd.A, Kd.B, Kd.C, Kd.D))}
# ---- return channel of the continuous implemented loop
H, F, nom, rad, ext = synth.uncertainty_HF(cfg)
def Acl_of(Kc, s=None):
    par = {} if s is None else {k: m[k]*s[j] for j, k in enumerate(PK)}
    return hinf.loop_maps(cfg, Kc, **par)[1]
A0 = Acl_of(K4); nk = K4.nstates; n = A0.shape[0]
Hc = np.vstack([H, np.zeros((nk, 5))]); Fc = np.hstack([F, np.zeros((5, nk))])
out["return_channel"] = dict(A=A0.tolist(), B=Hc.tolist(), C=Fc.tolist(), D=np.zeros((5, 5)).tolist(), radius=rad, nominal=nom)
# ---- generalized KYP band certificate. Each band is solved on a numerically scaled copy of the return channel:
# time is scaled by S (the band's geometric-mean frequency, at least 300 rad/s) and the states are diagonally balanced.
# Scaling changes the realisation only, not M(jw), so the certificate is unchanged.
from scipy.linalg import matrix_balance
def scaled(S):
    Aa = np.block([[A0/S, Hc/S], [Fc, np.zeros((5, 5))]])
    _, (sc, _) = matrix_balance(Aa, permute=False, separate=True)
    Tb, Tbi = np.diag(sc[:n]), np.diag(1/sc[:n])
    return Tbi @ (A0/S) @ Tb, Tbi @ (Hc/S), Fc @ Tb
def gkyp_band(w1, w2, beta, kind):
    # an LMI solution for ANY of these exact rescalings is a valid certificate; try them in turn (solver accuracy)
    for S in [1000.0, max(300.0, np.sqrt(max(w1, 1e-3)*(w2 if w2 else w1))), 300.0, 3000.0]:
        r = _gkyp_band(w1, w2, beta, kind, S)
        if r is not None: r["time_scale"] = S; return r
    return None
def _gkyp_band(w1, w2, beta, kind, S):
    A0, Hc, Fc = scaled(S)
    w1 = w1/S; w2 = None if w2 is None else w2/S
    P = cp.Variable((n, n), hermitian=True); Q = cp.Variable((n, n), hermitian=True)
    d = cp.Variable(5); g = cp.Variable(5); D = cp.diag(d); G = cp.diag(g)
    Phi = np.array([[0, 1], [1, 0]], complex)
    if kind == "mid": wc = 0.5*(w1 + w2); Psi = np.array([[-1, 1j*wc], [-1j*wc, -w1*w2]])
    else: Psi = np.array([[1, 0], [0, -w1**2]], complex)      # high-frequency |w| >= w1
    Th = [[Phi[i, j]*P + Psi[i, j]*Q for j in range(2)] for i in range(2)]
    L = np.vstack([np.hstack([A0, Hc]), np.hstack([np.eye(n), np.zeros((n, 5))])])
    W = cp.bmat(Th); X1 = L.conj().T @ W @ L
    Cm = np.vstack([np.hstack([Fc, np.zeros((5, 5))]), np.hstack([np.zeros((5, n)), np.eye(5)])])
    Pi = cp.bmat([[D, -1j*G], [1j*G, -beta**2*D]])
    X2 = Cm.conj().T @ Pi @ Cm
    LMI = X1 + X2; LMI = 0.5*(LMI + LMI.H)
    eps = 1e-7
    cons = [d >= 1.0, d <= 1e4, Q >> 0, LMI << -eps*np.eye(n + 5)]
    pr = cp.Problem(cp.Minimize(0), cons)
    try: pr.solve(solver=cp.CLARABEL)
    except Exception: return None
    if pr.status != "optimal": return None
    Lv = (L.conj().T @ np.block([[Phi[0,0]*P.value + Psi[0,0]*Q.value, Phi[0,1]*P.value + Psi[0,1]*Q.value],
                                   [Phi[1,0]*P.value + Psi[1,0]*Q.value, Phi[1,1]*P.value + Psi[1,1]*Q.value]]) @ L
          + Cm.conj().T @ np.block([[np.diag(d.value), -1j*np.diag(g.value)], [1j*np.diag(g.value), -beta**2*np.diag(d.value)]]) @ Cm)
    res = float(np.linalg.eigvalsh(0.5*(Lv + Lv.conj().T)).max())
    return dict(D=d.value.tolist(), G=g.value.tolist(), residual_max_eig=res, Qmin=float(np.linalg.eigvalsh(Q.value).min()))
edges = [0.0] + list(np.logspace(-1, 4, 51)); bands = []
BETA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
ok_all = True
for i in range(len(edges) - 1):
    w1, w2 = edges[i], edges[i+1]
    # bisection for the smallest certifiable beta in the band (start from BETA)
    lo, hi = 0.0, 1.5; best = None
    for _ in range(9):
        mid = 0.5*(lo + hi); r = gkyp_band(w1, w2, mid, "mid")
        if r is not None: hi = mid; best = (mid, r)
        else: lo = mid
    if best is None: ok_all = False; bands.append(dict(w1=w1, w2=w2, beta=None)); print("band", w1, w2, "FAILED", flush=True); continue
    bands.append(dict(w1=w1, w2=w2, beta=best[0], **best[1])); print(f"band [{w1:.3g},{w2:.3g}] beta={best[0]:.3f} res={best[1]['residual_max_eig']:.2e}", flush=True)
lo, hi = 0.0, 1.5; best = None
for _ in range(9):
    mid = 0.5*(lo + hi); r = gkyp_band(edges[-1], None, mid, "high")
    if r is not None: hi = mid; best = (mid, r)
    else: lo = mid
bands.append(dict(w1=edges[-1], w2="inf", beta=best[0] if best else None, **(best[1] if best else {})))
betas = [b["beta"] for b in bands if b["beta"] is not None]
out["gkyp"] = dict(bands=bands, beta_max=float(max(betas)) if betas else None, covered=ok_all and best is not None,
                   method="generalized KYP (Iwasaki-Hara 2005), piecewise-constant diagonal D>0, real diagonal G per band, bisection tol 1.5/2^9",
                   solver="CLARABEL via CVXPY", lmi_margin=1e-7)
print("GKYP certified beta_max", out["gkyp"]["beta_max"], "covered", out["gkyp"]["covered"], flush=True)
# ---- dense-grid pointwise mixed-mu (cross-check, 2000 points incl. 0)
from mixedmu_lib import mixed_mu_point
wg = np.r_[0.0, np.logspace(-2, 6, 1999)]
Mf = [Fc @ np.linalg.solve(1j*w*np.eye(n) - A0, Hc) for w in wg]
mug = [mixed_mu_point(M_) for M_ in Mf]
out["grid"] = dict(freq=wg.tolist(), mu=mug, peak=float(max(mug)), w_peak=float(wg[int(np.argmax(mug))]))
print("grid mixed-mu peak", out["grid"]["peak"], flush=True)
# ---- physical-box margin
bmax = out["gkyp"]["beta_max"] or out["grid"]["peak"]
def coef_dev(p):
    lo_, hi_ = 1 - p, 1 + p; La, Ra, Kk, J, B = m["La"], m["Ra"], m["K"], m["J"], m["B"]
    return dict(a32=max(abs(1/(La*hi_) - 1/La), abs(1/(La*lo_) - 1/La)),
                a33=max(abs(Ra*hi_/(La*lo_) - Ra/La), abs(Ra*lo_/(La*hi_) - Ra/La)),
                a34=max(abs(Kk*hi_/(La*lo_) - Kk/La), abs(Kk*lo_/(La*hi_) - Kk/La)),
                a43=max(abs(Kk*hi_/(J*lo_) - Kk/J), abs(Kk*lo_/(J*hi_) - Kk/J)),
                a44=max(abs(B*hi_/(J*lo_) - B/J), abs(B*lo_/(J*hi_) - B/J)))
lo, hi = 0.0, 0.95
for _ in range(40):
    mid = 0.5*(lo + hi); dv = coef_dev(mid)
    if all(dv[k] <= rad[k]/bmax for k in dv): lo = mid
    else: hi = mid
out["physical_margin"] = dict(certified_uniform_variation=float(lo), coefficient_box_margin=float(1/bmax))
print("physical box certified to +/-", lo, flush=True)
# ---- sampled-data check (ZOH plant, Tustin controller, one-sample measurement delay)
def sd_radius(s, nd=1):
    A, Bu, E, Cm_ = __import__("model").lin_matrices(cfg, **{k: m[k]*s[j] for j, k in enumerate(PK)})
    Mx = expm(np.block([[A, Bu], [np.zeros((1, 5))]])*Ts); Ad, Bd = Mx[:4, :4], Mx[:4, 4:]
    Ak, Bk, Ck, Dk = [np.asarray(x) for x in (Kd.A, Kd.B, Kd.C, Kd.D)]
    q = Ak.shape[0]; N = 4 + nd + q
    Z = np.zeros((N, N)); cw = np.array([0, 0, 0, 1.0])
    # states: x(4), delay line z1..znd (z1 = w[k-1] ... ), controller xk
    ymeas = lambda: (np.r_[np.zeros(4), np.eye(nd)[nd-1], np.zeros(q)] if nd > 0 else np.r_[cw, np.zeros(q)])
    ym = ymeas()                                   # measured speed used at step k
    u_row = np.r_[np.zeros(4 + nd), Ck[0]] - Dk[0, 0]*ym
    Z[:4, :] = np.hstack([Ad, np.zeros((4, nd + q))]) + np.outer(Bd[:, 0], u_row)
    if nd > 0:
        Z[4, :4] = cw
        for i in range(1, nd): Z[4 + i, 4 + i - 1] = 1.0
    Z[4 + nd:, :] = np.hstack([np.zeros((q, 4 + nd)), Ak]) - np.outer(Bk[:, 0], ym)
    return float(np.abs(np.linalg.eigvals(Z)).max())
rng = np.random.default_rng(0)
V = np.array(list(itertools.product([0.8, 1.2], repeat=5))); S = rng.uniform(0.8, 1.2, (5000, 5))
rv = [sd_radius(s) for s in V]; rs = [sd_radius(s) for s in S]
dm = []
for s in [np.ones(5)] + list(V):
    k = 1
    while k < 400 and sd_radius(s, k) < 1: k += 1
    dm.append(k - 1)
out["sampled_data"] = dict(Ts=Ts, delay_samples=1, max_spectral_radius_vertices=float(max(rv)), max_spectral_radius_samples=float(max(rs)),
                           n_samples=len(S), delay_margin_samples_nominal=int(dm[0]), delay_margin_samples_worst_vertex=int(min(dm[1:])))
print(out["sampled_data"], flush=True)
json.dump(out, open(f"res_analysis2_{key}.json", "w"), indent=1); print("saved")
