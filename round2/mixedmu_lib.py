import numpy as np, cvxpy as cp
def _feasible(M, beta):
    n = M.shape[0]; d = cp.Variable(n); g = cp.Variable(n); D = cp.diag(d); G = cp.diag(g)
    Mr, Mi = M.real, M.imag
    Re = Mr.T@D@Mr + Mi.T@D@Mi - (G@Mi + Mi.T@G) - beta**2*D
    Im = Mr.T@D@Mi - Mi.T@D@Mr + (G@Mr - Mr.T@G)
    Big = cp.bmat([[Re, -Im], [Im, Re]]); Bs = 0.5*(Big + Big.T)
    p = cp.Problem(cp.Minimize(0), [d >= 1e-6, d <= 1e6, Bs << -1e-9*np.eye(2*n)])
    try: p.solve(solver=cp.CLARABEL)
    except Exception: return False
    return p.status == "optimal"
def mixed_mu_point(M, iters=14):
    hi = np.linalg.svd(M, compute_uv=False)[0]*1.001 + 1e-12; lo = 0.0
    if not _feasible(M, hi): return float(hi)
    for _ in range(iters):
        mid = 0.5*(lo + hi); lo, hi = (lo, mid) if _feasible(M, mid) else (mid, hi)
    return float(hi)
