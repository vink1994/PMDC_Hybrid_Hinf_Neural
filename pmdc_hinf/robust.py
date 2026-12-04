"""Robust-stability analysis of the H-infinity backbone (Sec. 3.2-3.3).

* H-Delta-F factorisation of the five lumped coefficients, Eq. (12)
* uncertainty return channel M(s), Eq. (13)
* unscaled gain, complex-mu and mixed (real) mu upper bounds, LMI (14)
* quadratic-stability test over the vertices
* Routh-Hurwitz test of the closed-loop characteristic polynomial, Eq. (15)
"""
from __future__ import annotations

import itertools
import numpy as np
import control as ct

from .config import PlantParams
from .plant import state_space, lumped_coefficients, speed_tf_ss

UNC = PlantParams.UNCERTAIN


# ---------------------------------------------------------------------------
# parameter box
# ---------------------------------------------------------------------------
def vertices(p0: PlantParams, delta: float = 0.2, names=UNC):
    """All 2^n corners of the +/-delta box of the parameters ``names``."""
    out = []
    for signs in itertools.product((-1, 1), repeat=len(names)):
        out.append(p0.scaled(**{n: 1 + delta * s for n, s in zip(names, signs)}))
    return out


def random_samples(p0: PlantParams, n: int, delta: float = 0.2, rng=None, names=UNC):
    rng = np.random.default_rng(0) if rng is None else rng
    f = rng.uniform(1 - delta, 1 + delta, size=(n, len(names)))
    return [p0.scaled(**dict(zip(names, row))) for row in f]


def radii(p0: PlantParams, delta: float = 0.2) -> np.ndarray:
    """rho_ij = largest deviation of each lumped coefficient over the box.
    Each coefficient is monotone in every parameter, so the vertices suffice."""
    a0 = lumped_coefficients(p0)
    return np.max([np.abs(lumped_coefficients(q) - a0) for q in vertices(p0, delta)], axis=0)


def HF(rho: np.ndarray):
    """H (4x5) and F (5x4) of Eq. (12): A = A0 + H Delta F."""
    rows = (2, 2, 2, 3, 3)       # a32 a33 a34 a43 a44  (0-based row index)
    cols = (1, 2, 3, 2, 3)       # column index
    H = np.zeros((4, 5)); F = np.zeros((5, 4))
    for k, (i, j) in enumerate(zip(rows, cols)):
        H[i, k] = np.sqrt(rho[k])
        F[k, j] = np.sqrt(rho[k])
    return H, F


# ---------------------------------------------------------------------------
# closed loop
# ---------------------------------------------------------------------------
def closed_loop_matrix(p: PlantParams, K: ct.StateSpace) -> np.ndarray:
    """A_cl of plant (4) with u = K(s) (r - omega)."""
    A, Bu, _, C = state_space(p)
    Cw = C[:1, :]
    Ak, Bk, Ck, Dk = (np.asarray(m, float) for m in (K.A, K.B, K.C, K.D))
    top = np.hstack([A - Bu @ Dk @ Cw, Bu @ Ck])
    bot = np.hstack([-Bk @ Cw, Ak])
    return np.vstack([top, bot])


def return_channel(p0: PlantParams, K: ct.StateSpace, delta: float = 0.2):
    """State-space data (A_cl, H_c, F_c) of M(s) = F_c (sI - A_cl)^-1 H_c."""
    Acl = closed_loop_matrix(p0, K)
    H, F = HF(radii(p0, delta))
    nk = K.nstates
    Hc = np.vstack([H, np.zeros((nk, 5))])
    Fc = np.hstack([F, np.zeros((5, nk))])
    return Acl, Hc, Fc


def M_of_jw(Acl, Hc, Fc, w: float) -> np.ndarray:
    n = Acl.shape[0]
    return Fc @ np.linalg.solve(1j * w * np.eye(n) - Acl, Hc)


# ---------------------------------------------------------------------------
# mu upper bounds by LMI (14)
# ---------------------------------------------------------------------------
class MuBound:
    """Bisection on beta of the LMI (14)
         M^H D M + j(G M - M^H G) - beta^2 D < 0,  D > 0 diag,  G diag real.
    ``real=False`` fixes G = 0, which gives the complex-mu (D-scaling) bound.
    The Hermitian LMI is solved through its real 2n x 2n embedding
    [[Xr, -Xi], [Xi, Xr]] < 0."""

    def __init__(self, real: bool = True, solver: str | None = None):
        import cvxpy as cp
        self.cp, self.real, self.solver = cp, real, solver

    def _build(self, M: np.ndarray):
        cp = self.cp
        n = M.shape[0]
        d = cp.Variable(n)
        b2 = cp.Parameter(nonneg=True)
        D = cp.diag(d)
        Mr, Mi = M.real, M.imag
        Xr = Mr.T @ D @ Mr + Mi.T @ D @ Mi - b2 * D
        Xi = Mr.T @ D @ Mi - Mi.T @ D @ Mr
        cons = [d >= 1.0, d <= 1e4]
        if self.real:
            g = cp.Variable(n)
            G = cp.diag(g)
            Xr = Xr - (G @ Mi + Mi.T @ G)
            Xi = Xi + (G @ Mr - Mr.T @ G)
            cons.append(cp.abs(g) <= 1e4)
        big = cp.bmat([[Xr, -Xi], [Xi, Xr]])
        big = 0.5 * (big + big.T)
        # maximise the LMI margin t (bounded problem, always feasible):
        # the LMI (14) holds strictly iff the optimal t > 0
        t = cp.Variable()
        self._t = t
        cons += [big << -t * np.eye(2 * n), t <= 1.0]
        return cp.Problem(cp.Maximize(t), cons), b2

    def _feasible(self, prob, b2, beta) -> bool:
        cp = self.cp
        b2.value = beta ** 2
        try:
            prob.solve(solver=self.solver or cp.CLARABEL)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, eps=1e-9)
            except Exception:
                return False
        return prob.value is not None and prob.value > 1e-7

    def __call__(self, M: np.ndarray, tol: float = 1e-3) -> float:
        # scale M so that the bisection works on O(1) numbers
        s = max(np.linalg.norm(M, 2), 1e-12)
        Ms = M / s
        prob, b2 = self._build(Ms)
        hi = min(1.0, osborne_bound(Ms)) * 1.0001
        if not self._feasible(prob, b2, hi):
            hi = 1.0001
            if not self._feasible(prob, b2, hi):
                return s * hi
        lo = 0.0
        while hi - lo > tol * hi:
            mid = 0.5 * (lo + hi)
            if self._feasible(prob, b2, mid):
                hi = mid
            else:
                lo = mid
        return s * hi


def osborne_bound(M: np.ndarray, iters: int = 200) -> float:
    """Complex-mu upper bound min_D sigma_max(D M D^-1) by Osborne balancing
    of |M| (good starting value; the LMI gives the exact D-scaled bound)."""
    A = np.abs(M) + 1e-15
    d = np.ones(M.shape[0])
    for _ in range(iters):
        for i in range(len(d)):
            r = np.sum(A[i, :] * d[i] / d) - A[i, i]
            c = np.sum(A[:, i] * d / d[i]) - A[i, i]
            if r > 0 and c > 0:
                d[i] *= (c / r) ** 0.25
    Dm = np.diag(d)
    return float(np.linalg.norm(Dm @ M @ np.linalg.inv(Dm), 2))


def mu_sweep(Acl, Hc, Fc, w: np.ndarray, tol: float = 1e-3, verbose: bool = False):
    """Unscaled gain, complex-mu and mixed-mu upper bounds over a grid."""
    mr, mc = MuBound(real=True), MuBound(real=False)
    gain, cmu, rmu = [], [], []
    for i, wi in enumerate(w):
        M = M_of_jw(Acl, Hc, Fc, wi)
        gain.append(np.linalg.norm(M, 2))
        cmu.append(mc(M, tol))
        rmu.append(mr(M, tol))
        if verbose and i % 20 == 0:
            print(f"  w={wi:10.3g}  |M|={gain[-1]:.3f}  mu_c<={cmu[-1]:.3f}  mu_r<={rmu[-1]:.3f}")
    return np.array(gain), np.array(cmu), np.array(rmu)


def quadratic_stability(Acls, eps: float = 1e-6):
    """Common Lyapunov matrix P > 0 with A_i' P + P A_i < 0 for all vertices.
    Each A_i is similarity-scaled by the same diagonal T for conditioning."""
    import cvxpy as cp
    n = Acls[0].shape[0]
    # diagonal scaling from the nominal-ish average matrix
    Aavg = np.mean(Acls, axis=0)
    T = np.ones(n)
    Ab = np.abs(Aavg) + 1e-12
    for _ in range(50):
        for i in range(n):
            r = np.sum(Ab[i, :] * T[i] / T) - Ab[i, i]
            c = np.sum(Ab[:, i] * T / T[i]) - Ab[i, i]
            if r > 0 and c > 0:
                T[i] *= (c / r) ** 0.25
    Tm, Ti = np.diag(T), np.diag(1 / T)
    As = [Tm @ A @ Ti for A in Acls]
    s = max(np.abs(np.linalg.eigvals(A)).max() for A in As)
    As = [A / s for A in As]
    P = cp.Variable((n, n), symmetric=True)
    cons = [P >> np.eye(n)]
    cons += [A.T @ P + P @ A << -eps * np.eye(n) for A in As]
    prob = cp.Problem(cp.Minimize(cp.trace(P)), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS)
    if P.value is None:
        return False, prob.status, np.inf
    # a posteriori check of the solver's answer on the original matrices
    Pv = Tm @ P.value @ Tm                      # Lyapunov matrix in original coords
    worst = max(np.linalg.eigvalsh(A.T @ Pv + Pv @ A).max() / np.linalg.eigvalsh(Pv).max()
                for A in Acls)
    # require a decay margin well above round-off (relative 1e-8)
    ok = prob.status == "optimal" and worst < -1e-8 and np.linalg.eigvalsh(Pv).min() > 0
    return bool(ok), prob.status, float(worst)


# ---------------------------------------------------------------------------
# characteristic polynomial and Routh-Hurwitz, Eq. (15)
# ---------------------------------------------------------------------------
def _poly_det(Mp):
    """Determinant of a square matrix of polynomials (numpy poly1d entries)
    by Laplace expansion along the first row (n <= 6 here)."""
    n = len(Mp)
    if n == 1:
        return Mp[0][0]
    out = np.poly1d([0.0])
    for j in range(n):
        if np.all(Mp[0][j].coeffs == 0):
            continue
        minor = [row[:j] + row[j + 1:] for row in Mp[1:]]
        out = out + ((-1) ** j) * Mp[0][j] * _poly_det(minor)
    return out


def _sI_minus(A):
    n = A.shape[0]
    return [[np.poly1d([1.0, -A[i, j]]) if i == j else np.poly1d([-A[i, j]])
             for j in range(n)] for i in range(n)]


def ss_polys(A, B, C, D):
    """Numerator and denominator of a SISO state-space model from polynomial
    determinants (Rosenbrock), without eigenvalue computations."""
    A, B, C, D = (np.asarray(m, float) for m in (A, B, C, D))
    den = _poly_det(_sI_minus(A))
    n = A.shape[0]
    R = _sI_minus(A)
    R = [row + [np.poly1d([-B[i, 0]])] for i, row in enumerate(R)]
    R.append([np.poly1d([C[0, j]]) for j in range(n)] + [np.poly1d([D[0, 0]])])
    num = _poly_det(R)
    return num, den


class CharPoly:
    """p(s, q) = dG(s,q) dK(s) + nG(s,q) nK(s) for the unity-feedback loop."""

    def __init__(self, K: ct.StateSpace, scale: float = 1e3):
        # frequency scaling s = scale * s' keeps the coefficients well conditioned
        self.scale = scale
        Ak, Bk, Ck, Dk = (np.asarray(m, float) for m in (K.A, K.B, K.C, K.D))
        self.nK, self.dK = ss_polys(Ak / scale, Bk / scale, Ck, Dk)

    def __call__(self, p: PlantParams) -> np.ndarray:
        A, B, Cw, D = speed_tf_ss(p)
        s = self.scale
        nG, dG = ss_polys(A / s, B / s, Cw, D)
        c = (dG * self.dK + nG * self.nK).coeffs
        return c / c[0]


def routh_first_column(c: np.ndarray) -> np.ndarray:
    """First column of the Routh array of the polynomial with coefficients
    ``c`` (highest power first)."""
    c = np.asarray(c, float)
    n = len(c)
    ncol = (n + 1) // 2
    R = np.zeros((n, ncol))
    R[0, :len(c[0::2])] = c[0::2]
    R[1, :len(c[1::2])] = c[1::2]
    eps = 1e-12 * np.max(np.abs(c))
    for i in range(2, n):
        if R[i - 1, 0] == 0.0:
            R[i - 1, 0] = eps
        for j in range(ncol - 1):
            R[i, j] = (R[i - 1, 0] * R[i - 2, j + 1] - R[i - 2, 0] * R[i - 1, j + 1]) / R[i - 1, 0]
    return R[:, 0]


def is_hurwitz(c: np.ndarray) -> bool:
    fc = routh_first_column(c)
    return bool(np.all(fc > 0) or np.all(fc < 0))


def decay_and_damping(p: PlantParams, K: ct.StateSpace):
    lam = np.linalg.eigvals(closed_loop_matrix(p, K))
    zeta = -lam.real / np.maximum(np.abs(lam), 1e-12)
    return float(-lam.real.max()), float(zeta.min()), lam
