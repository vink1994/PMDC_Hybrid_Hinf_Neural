"""Mixed-sensitivity S/KS/T H-infinity design of the speed-loop backbone (scaled units)."""
import numpy as np, control as ct
from model import lin_matrices

SU, SW = 24.0, 100.0      # input scale [V], speed scale [rad/s]

def scaled_plant(cfg, **par):
    A, Bu, E, C = lin_matrices(cfg, **par)
    return ct.ss(A, Bu*SU, np.array([[0, 0, 0, 1.0/SW]]), 0)

def weights(wb=40.0, M=1.5, A1=1e-3, w2=0.3, wT=600.0, MT=1.25, eT=0.05):
    W1 = ct.tf([1/M, wb], [1, wb*A1])                    # |W1| ~ 1/A1 at DC -> integral action
    W2 = ct.tf([w2], [1])                                # control-effort penalty
    W3 = ct.tf([1/eT*0 + 1.0, wT/MT], [eT, wT]) if wT else None   # complementary sensitivity roll-off
    return W1, W2, W3

def design(cfg, wb=40.0, w2=0.3, wT=None, M=1.5, A1=1e-3):
    G = scaled_plant(cfg)
    W1 = ct.tf([1/M, wb], [1, wb*A1]); W2 = ct.tf([w2], [1])
    W3 = None
    if wT:
        # W3(s) = (s + wT/1.25)/(0.1 s + wT): small at low frequency, 10 at high frequency
        W3 = ct.tf([1.0, wT/1.25], [0.1, wT])
    K, CL, info = ct.mixsyn(G, W1, W2, W3)
    Kv = ct.ss(K.A, K.B, np.asarray(K.C)*SU/SW, np.asarray(K.D)*SU/SW)   # e [rad/s] -> u [V]
    return ct.minreal(Kv, verbose=False), float(info[0]), (W1, W2, W3)

def loop_maps(cfg, Kc, **par):
    """Closed loop (any plant parameters) with inputs [r, T_L, u_c, n] and outputs [w, e, u]."""
    A, Bu, E, C = lin_matrices(cfg, **par)
    Ak, Bk, Ck, Dk = [np.asarray(m) for m in (Kc.A, Kc.B, Kc.C, Kc.D)]
    cw = np.array([[0, 0, 0, 1.0]])
    # controller input e_m = r - w - n ; u = Ck xk + Dk e_m + u_c
    Acl = np.block([[A - Bu@Dk@cw, Bu@Ck], [-Bk@cw, Ak]])
    nk = Ak.shape[0]
    Bcl = np.hstack([np.vstack([Bu@Dk, Bk]),                     # r
                     np.vstack([E, np.zeros((nk, 1))]),          # T_L
                     np.vstack([Bu, np.zeros((nk, 1))]),         # u_c
                     np.vstack([-Bu@Dk, -Bk])])                  # n
    Ccl = np.vstack([np.hstack([cw, np.zeros((1, nk))]),
                     np.hstack([-cw, np.zeros((1, nk))]),
                     np.hstack([-Dk@cw, Ck])])
    Dcl = np.array([[0, 0, 0, 0], [1.0, 0, 0, 0], [Dk[0, 0], 0, 1.0, -Dk[0, 0]]])
    return ct.ss(Acl, Bcl, Ccl, Dcl), Acl

def hinf_norm(sys, w=None):
    w = np.logspace(-2, 6, 4000) if w is None else w
    H = sys.frequency_response(w).frdata
    s = np.array([np.linalg.svd(H[:, :, k], compute_uv=False)[0] for k in range(len(w))])
    k = int(np.argmax(s)); return float(s[k]), float(w[k])

def _worker(q, cfg, kw):
    try:
        K, g, _ = design(cfg, **kw)
        q.put((np.asarray(K.A), np.asarray(K.B), np.asarray(K.C), np.asarray(K.D), g))
    except Exception as e:
        q.put(None)

def safe_design(cfg, timeout=10.0, **kw):
    """Run the synthesis in a child process (some weight choices stall the Riccati solver)."""
    import multiprocessing as mp
    ctx = mp.get_context("fork"); q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, cfg, kw)); p.start(); p.join(timeout)
    if p.is_alive():
        p.kill(); p.join(); return None
    r = q.get() if not q.empty() else None
    if r is None: return None
    A, B, C, D, g = r
    return ct.ss(A, B, C, D), g

def design_int(cfg, wb=40.0, w2=0.3, M=1.5, A1=1e-2, wT=2000.0, eps=0.5):
    """Mixed-sensitivity design on the integrator-augmented plant G(s)/s (true integral action);
    W2 then penalises the rate of the control voltage. Returns K(s) = K_a(s)/s mapping e [rad/s] -> u [V]."""
    G = scaled_plant(cfg)
    Ga = ct.series(ct.tf2ss(ct.tf([1.0], [1.0, eps])), G)      # design with 1/(s+eps), implement with 1/s
    W1 = ct.tf([1/M, wb], [1, wb*A1]); W2 = ct.tf([w2], [1])
    W3 = ct.tf([1.0, wT/1.25], [0.1, wT]) if wT else None
    Ka, CL, info = ct.mixsyn(Ga, W1, W2, W3)
    K = ct.series(Ka, ct.tf2ss(ct.tf([1.0], [1.0, 0.0])))
    K = ct.ss(K.A, K.B, np.asarray(K.C)*SU/SW, np.asarray(K.D)*SU/SW)
    return ct.minreal(K, verbose=False), float(info[0]), (W1, W2, W3)

def _worker_int(q, cfg, kw):
    try:
        K, g, _ = design_int(cfg, **kw)
        q.put((np.asarray(K.A), np.asarray(K.B), np.asarray(K.C), np.asarray(K.D), g))
    except Exception:
        q.put(None)

def safe_design_int(cfg, timeout=10.0, **kw):
    import multiprocessing as mp
    ctx = mp.get_context("fork"); q = ctx.Queue()
    p = ctx.Process(target=_worker_int, args=(q, cfg, kw)); p.start(); p.join(timeout)
    if p.is_alive():
        p.kill(); p.join(); return None
    r = q.get() if not q.empty() else None
    if r is None: return None
    A, B, C, D, g = r
    return ct.ss(A, B, C, D), g

def implement(K, wfast=1e6, Ts=1e-4):
    """Implemented backbone: modes faster than wfast rad/s (far beyond the Tustin range 2/Ts) are residualised
    (DC-matched), then exactly cancelling pole-zero pairs are removed. Returns (K_impl, max relative frequency-
    response error up to the Nyquist frequency)."""
    Km, _ = ct.canonical_form(K, "modal"); A = np.asarray(Km.A); nst = A.shape[0]
    fast = [i for i in range(nst) if abs(A[i, i]) > wfast and (i == 0 or abs(A[i, i-1]) < 1e-9) and (i == nst-1 or abs(A[i+1, i]) < 1e-9)]
    Kr = ct.modred(Km, fast, method="matchdc") if fast else Km
    Kr = ct.minreal(Kr, tol=1e-6, verbose=False)
    w = np.logspace(-2, np.log10(np.pi/Ts), 600)
    err = max(abs(K(1j*x) - Kr(1j*x))/abs(K(1j*x)) for x in w)
    return Kr, float(err)
