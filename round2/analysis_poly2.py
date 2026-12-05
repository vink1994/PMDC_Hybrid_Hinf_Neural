"""Round 2: run on the implemented (reduced) backbone of the proposed loop (build2, TUNED file).
Robust-stability analysis of the H-inf backbone: characteristic polynomial / Routh-Hurwitz over the
physical +/-20 % box, stability-region boundary, H-Delta-F return-channel gain, D-scaled mu bound, LMI
quadratic-stability certificate, and channel gains used in Theorem 1."""
import numpy as np, itertools, json, control as ct, cvxpy as cp
from scipy.optimize import minimize
import hinf, synth
from common import cfg, Ts, PK
import build2
TUNED = build2.T; K = build2.backbone("HYB"); m = cfg["motor"]
out = {}
Kc = dict(A=np.asarray(K.A).tolist(), B=np.asarray(K.B).tolist(), C=np.asarray(K.C).tolist(), D=np.asarray(K.D).tolist())
Kd = ct.c2d(K, Ts, method="tustin")
out["controller"] = dict(order=int(K.nstates), gamma=TUNED["HYB"]["gamma"], wb=TUNED["HYB"]["wb"], w2=TUNED["HYB"]["w2"],
                         poles=[complex(p).__repr__() for p in np.linalg.eigvals(K.A)], cont=Kc,
                         disc=dict(A=np.asarray(Kd.A).tolist(), B=np.asarray(Kd.B).tolist(),
                                   C=np.asarray(Kd.C).tolist(), D=np.asarray(Kd.D).tolist()))
zk = ct.zeros(K) if hasattr(ct, "zeros") else K.zeros()
out["controller"]["zeros"] = [repr(complex(z)) for z in zk]
def Acl_of(s):
    return hinf.loop_maps(cfg, K, **{k: m[k]*s[j] for j, k in enumerate(PK)})[1]
def routh_ok(c):
    c = np.real(np.asarray(c, float)); n = len(c)
    if np.any(c <= 0): return False
    R = [list(c[0::2]), list(c[1::2])]
    w = len(R[0]); R[1] += [0.0]*(w - len(R[1]))
    for i in range(2, n):
        a, b = R[-2], R[-1]
        if abs(b[0]) < 1e-300: return False
        row = [(b[0]*a[j+1] - a[0]*b[j+1])/b[0] if j+1 < w else 0.0 for j in range(w)]
        R.append(row)
    col = [r[0] for r in R]
    return all(x > 0 for x in col)
# nominal characteristic polynomial
A0 = Acl_of(np.ones(5)); cp0 = np.poly(A0)
out["charpoly_nominal"] = dict(degree=len(cp0)-1, coeffs=[float(np.real(x)) for x in cp0/cp0[0]],
                               routh=routh_ok(cp0/cp0[0]), max_re=float(np.max(np.linalg.eigvals(A0).real)))
# vertices + random samples of the physical box
rng = np.random.default_rng(0)
V = np.array(list(itertools.product([0.8, 1.2], repeat=5)))
S = rng.uniform(0.8, 1.2, size=(20000, 5))
def scan(X):
    mx = []; rh = []; zmin = []
    for s in X:
        A = Acl_of(s); ev = np.linalg.eigvals(A); mx.append(ev.real.max())
        c = np.poly(A); rh.append(routh_ok(c/c[0]))
        zz = -ev.real/np.abs(ev); zmin.append(zz.min())
    return np.array(mx), np.array(rh), np.array(zmin)
mv, rv, zv = scan(V); ms, rs, zs = scan(S)
out["box20"] = dict(vertices_all_hurwitz=bool(rv.all()), samples_all_hurwitz=bool(rs.all()),
                    max_re_worst=float(max(mv.max(), ms.max())), min_damping=float(min(zv.min(), zs.min())),
                    n_samples=int(len(S)), worst_vertex=V[int(np.argmax(mv))].tolist())
# largest uniform box scale rho with all vertices + samples Hurwitz
def stable_rho(rho):
    X = np.vstack([1 + rho*(2*V - 2.0), 1 + rho*rng.uniform(-1, 1, size=(1500, 5))])
    X = np.clip(X, 0.02, None)
    return all(np.max(np.linalg.eigvals(Acl_of(s)).real) < 0 for s in X)
lo, hi = 0.2, 0.98
if stable_rho(hi): rho = hi
else:
    for _ in range(14):
        mid = 0.5*(lo + hi); lo, hi = (mid, hi) if stable_rho(mid) else (lo, mid)
    rho = lo
out["rho_star"] = float(rho)
# 2-D stability maps
grid = np.linspace(0.3, 1.7, 141); maps = {}
for name, (i, j) in {"Ra_J": (0, 3), "K_J": (2, 3), "La_J": (1, 3)}.items():
    Z = np.zeros((len(grid), len(grid)))
    for a, ga in enumerate(grid):
        for b, gb in enumerate(grid):
            s = np.ones(5); s[i] = ga; s[j] = gb
            Z[b, a] = np.max(np.linalg.eigvals(Acl_of(s)).real)
    maps[name] = Z.tolist()
out["maps"] = dict(grid=grid.tolist(), Z=maps)
# H-Delta-F return channel and D-scaled mu upper bound
H, F, nom, rad, ext = synth.uncertainty_HF(cfg)
nk = K.nstates
Hc = np.vstack([H, np.zeros((nk, 5))]); Fc = np.hstack([F, np.zeros((5, nk))])
Mret = ct.ss(A0, Hc, Fc, np.zeros((5, 5)))
w = np.logspace(-1, 5, 400); Mf = Mret.frequency_response(w).frdata
sv = np.array([np.linalg.svd(Mf[:, :, k], compute_uv=False)[0] for k in range(len(w))])
def dscaled(Mk):
    f = lambda x: np.linalg.svd(np.diag(np.exp(np.r_[0, x]))@Mk@np.diag(np.exp(-np.r_[0, x])), compute_uv=False)[0]
    r = minimize(f, np.zeros(4), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-6, fatol=1e-9))
    return r.fun
mu = np.array([dscaled(Mf[:, :, k]) for k in range(len(w))])
out["return_channel"] = dict(H=H.tolist(), F=F.tolist(), radius=rad, nominal=nom, extremes=ext,
                             unscaled_peak=float(sv.max()), unscaled_w=float(w[int(np.argmax(sv))]),
                             mu_ub_peak=float(mu.max()), mu_ub_w=float(w[int(np.argmax(mu))]),
                             freq=w.tolist(), sv=sv.tolist(), mu=mu.tolist())
# LMI quadratic stability over the 32 vertices of the lumped-coefficient box
Tsc = np.diag(np.r_[[10, 24, 10, 100], np.ones(nk)]); Ti = np.linalg.inv(Tsc)
verts = [Ti@(A0 + Hc@np.diag(d)@Fc)@Tsc for d in itertools.product([-1, 1], repeat=5)]
n = A0.shape[0]; P = cp.Variable((n, n), symmetric=True); eps = 1e-3
cons = [P >> np.eye(n)] + [Av.T@P + P@Av << -eps*np.eye(n) for Av in verts]
prob = cp.Problem(cp.Minimize(cp.trace(P)), cons)
try:
    prob.solve(solver=cp.CLARABEL); status = prob.status
except Exception as e:
    status = "error: " + str(e)[:80]
lmi = dict(status=status, n_vertices=len(verts))
if P.value is not None and status in ("optimal", "optimal_inaccurate"):
    Pv = P.value; lmi["min_eig_P"] = float(np.linalg.eigvalsh(Pv).min())
    lmi["max_eig_lyap"] = float(max(np.linalg.eigvalsh(Av.T@Pv + Pv@Av).max() for Av in verts))
    lmi["cond_P"] = float(np.linalg.cond(Pv))
out["lmi"] = lmi
# lumped-box vertex eigenvalues (time-invariant check of the enclosing polytope)
out["lumped_vertices_max_re"] = float(max(np.max(np.linalg.eigvals(A0 + Hc@np.diag(d)@Fc).real)
                                          for d in itertools.product([-1, 1], repeat=5)))
# channel gains for Theorem 1 (nominal and worst corner)
def gains(s):
    Sy, _ = hinf.loop_maps(cfg, K, **{k: m[k]*s[j] for j, k in enumerate(PK)})
    tt = np.linspace(0, 2.0, 40001)
    g = {}
    for nm_, (o, i) in {"e_TL": (1, 1), "e_uc": (1, 2), "u_TL": (2, 1)}.items():
        h = ct.impulse_response(Sy[o, i], tt).outputs; g[nm_ + "_L1"] = float(np.sum(np.abs(h))*(tt[1]-tt[0]))
        g[nm_ + "_Hinf"] = hinf.hinf_norm(Sy[o, i])[0]
    return g
out["gains_nominal"] = gains(np.ones(5))
out["gains_worst"] = {k: max(gains(s)[k] for s in V) for k in out["gains_nominal"]}
json.dump(out, open("res_analysis_poly2_HYB.json", "w"), indent=1)
print({k: v for k, v in out.items() if k not in ("maps", "return_channel", "controller")})
print("ret", out["return_channel"]["unscaled_peak"], out["return_channel"]["mu_ub_peak"])
