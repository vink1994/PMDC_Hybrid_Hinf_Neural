"""H-infinity output-feedback synthesis on the generalized plant and the H-Delta-F uncertainty factorisation."""
import numpy as np, control as ct
from model import lin_matrices

def uncertainty_HF(cfg):
    """Lumped-coefficient factorisation Delta_A = H Delta F, Delta = diag(d1..d5), |di|<=1.
    Coefficients: a32=1/La, a33=-Ra/La, a34=-K/La, a43=K/J, a44=-B/J. Radius = max deviation
    over the box of independent +/-rel variations of Ra, La, K, J, B."""
    m = cfg["motor"]; r = cfg["uncertainty"]["rel"]
    lo, hi = 1 - r, 1 + r
    nom = dict(a32=1/m["La"], a33=-m["Ra"]/m["La"], a34=-m["K"]/m["La"],
               a43=m["K"]/m["J"], a44=-m["B"]/m["J"])
    ext = dict(a32=[1/(m["La"]*hi), 1/(m["La"]*lo)],
               a33=[-m["Ra"]*hi/(m["La"]*lo), -m["Ra"]*lo/(m["La"]*hi)],
               a34=[-m["K"]*hi/(m["La"]*lo), -m["K"]*lo/(m["La"]*hi)],
               a43=[m["K"]*lo/(m["J"]*hi), m["K"]*hi/(m["J"]*lo)],
               a44=[-m["B"]*hi/(m["J"]*lo), -m["B"]*lo/(m["J"]*hi)])
    pos = dict(a32=(2, 1), a33=(2, 2), a34=(2, 3), a43=(3, 2), a44=(3, 3))
    keys = ["a32", "a33", "a34", "a43", "a44"]
    H = np.zeros((4, 5)); F = np.zeros((5, 4)); rad = {}
    for j, k in enumerate(keys):
        rk = max(abs(ext[k][0]-nom[k]), abs(ext[k][1]-nom[k])); rad[k] = rk
        i, l = pos[k]
        H[i, j] = np.sqrt(rk); F[j, l] = np.sqrt(rk)
    return H, F, nom, rad, ext

def generalized_plant(cfg, wb=60.0, M=2.0, A1=1e-3, w2=0.02, Wd=0.4, wn1=1e-4, wn2=1e-4, with_delta=False):
    A, Bu, E, C = lin_matrices(cfg)
    a = wb*A1
    # augmented state [x(4), xw]
    Ag = np.zeros((5, 5)); Ag[:4, :4] = A; Ag[4, 4] = -a; Ag[4, 3] = -1.0   # xw_dot = -a xw + (r - w)
    # exogenous inputs: [r, dt (T_L = Wd*dt), n1, n2]
    B1 = np.zeros((5, 4)); B1[4, 0] = 1.0; B1[:4, 1:2] = E*Wd
    B2 = np.zeros((5, 1)); B2[:4, :] = Bu
    # regulated outputs: z1 = W1 e, z2 = w2 u
    C1 = np.zeros((2, 5)); C1[0, 4] = (M*wb - a)/M; C1[0, 3] = -1/M
    D11 = np.zeros((2, 4)); D11[0, 0] = 1/M
    D12 = np.array([[0.0], [w2]])
    # measurements: y1 = r - w - wn1*n1 ; y2 = ia + wn2*n2
    C2 = np.zeros((2, 5)); C2[0, 3] = -1.0; C2[1, 2] = 1.0
    D21 = np.array([[1.0, 0, -wn1, 0], [0, 0, 0, wn2]])
    D22 = np.zeros((2, 1))
    if with_delta:
        H, F, *_ = uncertainty_HF(cfg)
        B1 = np.hstack([np.vstack([H, np.zeros((1, 5))]), B1])
        D11 = np.hstack([np.zeros((2, 5)), D11]); D21 = np.hstack([np.zeros((2, 5)), D21])
        C1 = np.vstack([np.hstack([F, np.zeros((5, 1))]), C1])
        D11 = np.vstack([np.zeros((5, D11.shape[1])), D11]); D12 = np.vstack([np.zeros((5, 1)), D12])
    Bg = np.hstack([B1, B2]); Cg = np.vstack([C1, C2])
    Dg = np.block([[D11, D12], [D21, D22]])
    return ct.ss(Ag, Bg, Cg, Dg)

def synthesize(cfg, **kw):
    P = generalized_plant(cfg, **kw)
    K, CL, gam, rcond = ct.hinfsyn(P, 2, 1)
    return K, CL, float(gam), P

def closed_loop_A(cfg, K, Ra=None, La=None, Kt=None, J=None, B=None, Kd=None):
    """Closed-loop A of plant (any parameters) with controller K(s): u = K [r - w; ia]."""
    A, Bu, E, C = lin_matrices(cfg, Ra, La, Kt, J, B)
    Ak, Bk, Ck, Dk = [np.asarray(m) for m in (K.A, K.B, K.C, K.D)]
    # y = [ -w ; ia ] (r = 0 for stability)
    Cy = np.array([[0, 0, 0, -1.0], [0, 0, 1.0, 0]])
    Acl = np.block([[A + Bu@Dk@Cy, Bu@Ck], [Bk@Cy, Ak]])
    return Acl

def channel_systems(cfg, K):
    """Nominal closed loop with inputs [r, T_L, u_c, a(Delta)] and outputs [e, u, b(Delta)]."""
    A, Bu, E, C = lin_matrices(cfg); H, F, *_ = uncertainty_HF(cfg)
    Ak, Bk, Ck, Dk = [np.asarray(m) for m in (K.A, K.B, K.C, K.D)]
    nk = Ak.shape[0]
    Cy = np.array([[0, 0, 0, -1.0], [0, 0, 1.0, 0]]); Dr = np.array([[1.0], [0.0]])
    Acl = np.block([[A + Bu@Dk@Cy, Bu@Ck], [Bk@Cy, Ak]])
    Br = np.vstack([Bu@Dk@Dr, Bk@Dr]); Bt = np.vstack([E, np.zeros((nk, 1))])
    Bc = np.vstack([Bu, np.zeros((nk, 1))]); Ba = np.vstack([H, np.zeros((nk, 5))])
    Ce = np.hstack([np.array([[0, 0, 0, -1.0]]), np.zeros((1, nk))])
    Cu = np.hstack([Dk@Cy, Ck]); Cb = np.hstack([F, np.zeros((5, nk))])
    Ball = np.hstack([Br, Bt, Bc, Ba]); Call = np.vstack([Ce, Cu, Cb])
    Dall = np.zeros((Call.shape[0], Ball.shape[1])); Dall[0, 0] = 1.0; Dall[1, 0] = (Dk@Dr)[0, 0]
    return ct.ss(Acl, Ball, Call, Dall)

def synthesize_scaled(cfg, w0=1000.0, **kw):
    """Numerically robust synthesis: state scaling + frequency scaling s = w0*s_tilde, then unscale."""
    P = generalized_plant(cfg, **kw)
    A, B, C, D = [np.asarray(m) for m in (P.A, P.B, P.C, P.D)]
    sx = np.array([10.0, 24.0, 10.0, 100.0, 1.0])     # iL [A], vC [V], ia [A], w [rad/s], weight state
    T = np.diag(sx); Ti = np.diag(1/sx)
    As = Ti@A@T/w0; Bs = Ti@B/w0; Cs = C@T
    Ps = ct.ss(As, Bs, Cs, D)
    Ks, CLs, gam, rc = ct.hinfsyn(Ps, 2, 1)
    K = ct.ss(np.asarray(Ks.A)*w0, np.asarray(Ks.B)*w0, Ks.C, Ks.D)
    return K, float(gam), P

def hinf_norm(sys, w=None):
    w = np.logspace(-3, 6, 3000) if w is None else w
    H = sys.frequency_response(w).frdata
    s = [np.linalg.svd(H[:, :, k], compute_uv=False)[0] for k in range(len(w))]
    k = int(np.argmax(s)); return s[k], w[k]

def lft_cl(P, K, nmeas=2, ncon=1):
    return ct.lft(P, K, ncon, nmeas)
