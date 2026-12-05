"""Discrete-time controllers (vectorised over a batch of runs). All share the same
measurement path, current-limit window, duty saturation and conditional-integration anti-windup."""
import numpy as np, control as ct
from numpy.polynomial import legendre as npleg

class HinfController:
    name = "H-inf only"
    def __init__(self, K, Ts, n):
        Ks = K if isinstance(K, (list, tuple)) else [K]*n
        mats = [ct.c2d(k, Ts, method="tustin") for k in Ks]
        nk = max(m.nstates for m in mats)
        self.A = np.zeros((n, nk, nk)); self.B = np.zeros((n, nk)); self.C = np.zeros((n, nk)); self.D = np.zeros(n)
        for j, m in enumerate(mats):
            q = m.nstates
            self.A[j, :q, :q] = m.A; self.B[j, :q] = np.asarray(m.B)[:, 0]
            self.C[j, :q] = np.asarray(m.C)[0]; self.D[j] = np.asarray(m.D)[0, 0]
        self.x = np.zeros((n, nk))
    def base(self, e):
        return np.sum(self.x*self.C, 1) + self.D*e
    def update(self, e, sat):
        xn = np.einsum("nij,nj->ni", self.A, self.x) + self.B*e[:, None]
        self.x = np.where(sat[:, None], self.x, xn)
    def command(self, meas):
        return self.base(meas["e"])
    def post(self, meas, sat):
        self.update(meas["e"], sat)

def legendre_basis(xi, N):
    """Tensor Legendre basis of total degree <= N on xi in [-1,1]^2; |phi_k| <= 1."""
    P1 = np.stack([npleg.legval(xi[:, 0], np.eye(N+1)[k]) for k in range(N+1)], 1)
    P2 = np.stack([npleg.legval(xi[:, 1], np.eye(N+1)[k]) for k in range(N+1)], 1)
    cols = [P1[:, i]*P2[:, j] for i in range(N+1) for j in range(N+1) if i + j <= N]
    return np.stack(cols, 1)

class HybridController(HinfController):
    """H-inf backbone + Legendre-basis adaptive load-torque estimator with ball projection."""
    name = "Proposed (H-inf + LNN)"
    def __init__(self, K, Ts, n, cfg, N=3, Gamma=2.0, ell=0.08, Tmax=0.6, adapt=True, tau_f=0.0, rmax=None, Kr=0.0, zeta=0.1, w3p=36.0, tau_m=0.0, use_wind=True, use_current=True):
        super().__init__(K, Ts, n)
        self.use_wind, self.use_current = use_wind, use_current; self.ihat = np.zeros(n)
        self.am = np.exp(-Ts/tau_m) if tau_m > 0 else 0.0; self.wf = None
        # 3P resonant branch C(s) = Kr*2*zeta*w*s/(s^2+2*zeta*w*s+w^2), Tustin with prewarping at w
        Kr = np.broadcast_to(np.asarray(Kr, float), (n,)); zt = np.broadcast_to(np.asarray(zeta, float), (n,))
        c = w3p/np.tan(w3p*Ts/2)
        a0 = c**2 + 2*zt*w3p*c + w3p**2
        self.rb = np.stack([Kr*2*zt*w3p*c/a0, np.zeros(n), -Kr*2*zt*w3p*c/a0], 1)
        self.ra = np.stack([np.ones(n), (2*w3p**2 - 2*c**2)/a0, (c**2 - 2*zt*w3p*c + w3p**2)/a0], 1)
        self.rx = np.zeros((n, 2)); self.ry = np.zeros((n, 2)); self.u3p = np.zeros(n); self.has_r = np.any(Kr != 0)
        self.tau_f = np.broadcast_to(np.asarray(tau_f, float), (n,)).copy()
        self.rmax = None if rmax is None else np.broadcast_to(np.asarray(rmax, float), (n,)).copy()
        self.uf = np.zeros(n)
        m = cfg["motor"]; self.m = m; self.Ts = Ts; self.N = N
        self.p = (N+1)*(N+2)//2
        self.Gamma, self.ell, self.Tmax, self.adapt = Gamma, ell, Tmax, adapt
        self.th = np.zeros((n, self.p)); self.wh = np.zeros(n)
        self.ktau = m["Ra"]/m["K"]                      # V per N m  (static armature inversion)
        self.TLhat = np.zeros(n); self.phi = None
    def regress(self, meas):
        v1 = np.clip((meas["v"] - 11.0)/8.0, -1, 1) if self.use_wind else np.zeros_like(meas["w"])
        xi = np.stack([v1, np.clip(meas["w"]/150.0, -1, 1)], 1)
        return legendre_basis(xi, self.N)
    def ferr(self, meas):
        if self.am == 0.0: return meas["e"]
        if self.wf is None: self.wf = meas["w"].copy()
        self.wf = self.am*self.wf + (1 - self.am)*meas["w"]
        self._ef = meas["r"] - self.wf; return self._ef
    def command(self, meas):
        ef = self.ferr(meas)
        self.phi = self.regress(meas)
        self.TLhat = np.clip(np.sum(self.th*self.phi, 1), -self.Tmax, self.Tmax)
        ucr = self.ktau*self.TLhat
        # first-order filter on the compensation branch (exact discretisation), tau_f = 0 -> no filter
        a = np.where(self.tau_f > 0, np.exp(-self.Ts/np.maximum(self.tau_f, 1e-12)), 0.0)
        uff = a*self.uf + (1 - a)*ucr
        if self.rmax is not None:      # slew-rate limiter on the compensation branch
            step = self.rmax*self.Ts
            uff = self.uf + np.clip(uff - self.uf, -step, step)
        self.uf = uff
        if self.has_r:
            e = ef
            self.u3p = self.rb[:, 0]*e + self.rb[:, 1]*self.rx[:, 0] + self.rb[:, 2]*self.rx[:, 1] - self.ra[:, 1]*self.ry[:, 0] - self.ra[:, 2]*self.ry[:, 1]
        self._e_used = ef
        return self.base(ef) + self.uf + self.u3p
    def post(self, meas, sat):
        self.update(self._e_used, sat)
        if self.has_r:
            e = self._e_used
            nx = np.stack([e, self.rx[:, 0]], 1); ny = np.stack([self.u3p, self.ry[:, 0]], 1)
            self.rx = np.where(sat[:, None], self.rx, nx); self.ry = np.where(sat[:, None], self.ry, ny)
        m = self.m; eps = meas["w"] - self.wh
        # observer of the mechanical equation with the estimated load
        if self.use_current:
            icur = meas["i"]
        else:   # model-based current estimate from the applied voltage (no current sensor)
            self.ihat = self.ihat + self.Ts*(meas["u_applied"] - m["Ra"]*self.ihat - m["K"]*meas["w"])/m["La"]
            icur = self.ihat
        self.wh = self.wh + self.Ts*(m["K"]*icur - m["B"]*meas["w"] - self.TLhat + self.ell*eps)/m["J"]
        if self.adapt:
            th = self.th - self.Ts*np.reshape(self.Gamma, (-1, 1))*self.phi*eps[:, None]          # theta_dot = -Gamma*phi*eps
            nr = np.linalg.norm(th, axis=1, keepdims=True)
            self.th = np.where(nr > self.Tmax, th*self.Tmax/nr, th)            # projection onto ||theta||<=Tmax

class PIController:
    name = "PI (tuned)"
    def __init__(self, Kp, Ki, Ts, n):
        self.Kp, self.Ki, self.Ts = Kp, Ki, Ts; self.I = np.zeros(n)
    def command(self, meas):
        return self.Kp*meas["e"] + self.I
    def post(self, meas, sat):
        self.I = np.where(sat, self.I, self.I + self.Ki*self.Ts*meas["e"])

class ADRCController:
    """First-order linear ADRC (bandwidth parameterisation), b0 = K/(J Ra)."""
    name = "LADRC (tuned)"
    def __init__(self, wc, wo, Ts, n, cfg):
        m = cfg["motor"]; self.b0 = m["K"]/(m["J"]*m["Ra"])
        self.wc, self.wo, self.Ts = wc, wo, Ts
        self.z1 = np.zeros(n); self.z2 = np.zeros(n); self.u = np.zeros(n)
    def command(self, meas):
        self.u = (self.wc*(meas["r"] - self.z1) - self.z2)/self.b0
        return self.u
    def post(self, meas, sat):
        e = meas["w"] - self.z1
        z1 = self.z1 + self.Ts*(self.z2 + self.b0*meas["u_applied"] + 2*self.wo*e)
        z2 = self.z2 + self.Ts*(self.wo**2*e)
        self.z1, self.z2 = z1, z2


class ADRCRes(ADRCController):
    name = "LADRC + 3P resonant"
    def __init__(self, wc, wo, Ts, n, cfg, Kr=1.0, zeta=0.1, w3p=36.0):
        super().__init__(wc, wo, Ts, n, cfg)
        c = w3p/np.tan(w3p*Ts/2); a0 = c**2 + 2*zeta*w3p*c + w3p**2
        self.b = np.array([Kr*2*zeta*w3p*c/a0, 0.0, -Kr*2*zeta*w3p*c/a0]); self.a = np.array([1.0, (2*w3p**2 - 2*c**2)/a0, (c**2 - 2*zeta*w3p*c + w3p**2)/a0])
        self.rx = np.zeros((n, 2)); self.ry = np.zeros((n, 2)); self.u3p = np.zeros(n)
    def command(self, meas):
        e = meas["e"]
        self.u3p = self.b[0]*e + self.b[1]*self.rx[:, 0] + self.b[2]*self.rx[:, 1] - self.a[1]*self.ry[:, 0] - self.a[2]*self.ry[:, 1]
        return super().command(meas) + self.u3p
    def post(self, meas, sat):
        super().post(meas, sat)
        nx = np.stack([meas["e"], self.rx[:, 0]], 1); ny = np.stack([self.u3p, self.ry[:, 0]], 1)
        self.rx = np.where(sat[:, None], self.rx, nx); self.ry = np.where(sat[:, None], self.ry, ny)


# ------------------------------------------------------------------ Round-2 additions
class AOSMC:
    """Adaptive observer + sliding-surface speed controller of Oucheriah & Azad (AIMS EEE, 2026),
    re-implemented for the present plant (no converter load resistor): full-order estimator driven by the
    applied duty, correction on measured speed only, load-torque adaptation tau_hat' = -gamma*(ke/km)*x4_tilde,
    equilibrium mapping and inductor-current sliding surface. Speed sensor only."""
    name = "AO-SMC (2026)"
    def __init__(self, gamma, Ks, K4, Ts, n, cfg, kw=0.0):
        m, c = cfg["motor"], cfg["converter"]
        self.m, self.c, self.Ts = m, c, Ts
        # kw [rad/s]: speed-error term added to the current reference; required here because, without the
        # converter load resistor of the original plant, the equilibrium map alone does not fix the speed.
        self.kw = np.broadcast_to(np.asarray(kw, float), (n,)).copy(); self.dx4 = np.zeros(n)
        self.g = np.broadcast_to(np.asarray(gamma, float), (n,)).copy()
        self.Ks = np.broadcast_to(np.asarray(Ks, float), (n,)).copy()
        self.K4 = np.broadcast_to(np.asarray(K4, float), (n,)).copy()
        self.x = np.zeros((n, 4)); self.tau = np.zeros(n); self.rprev = None; self.u = np.zeros(n)
    def command(self, meas):
        m, c = self.m, self.c; r = meas["r"]
        rdot = np.zeros_like(r)                     # constant-reference design (as in the original paper)
        x1, x2 = self.x[:, 0], self.x[:, 1]
        xt4 = meas["w"] - self.x[:, 3]
        taud = -self.g*(m["K"]/m["K"])*xt4
        x3s = (m["B"]*r + self.tau + m["J"]*rdot + self.kw*m["J"]*(r - self.x[:, 3]))/m["K"]; x1s = x3s
        x1sdot = (m["B"]*rdot + taud - self.kw*m["J"]*self.dx4)/m["K"]
        sig = x1 - x1s
        V = x2 + c["rL"]*x1 + c["Lf"]*x1sdot - self.Ks*sig
        self.u = V; self._taud = taud; self._xt4 = xt4
        return V                                     # commanded converter input voltage d*Vin
    def post(self, meas, sat):
        m, c, Ts = self.m, self.c, self.Ts
        x1, x2, x3, x4 = self.x.T; u = meas["u_applied"]
        dx1 = (u - x2 - c["rL"]*x1)/c["Lf"]; dx2 = (x1 - x3)/c["Cf"]
        dx3 = (x2 - m["Ra"]*x3 - m["K"]*x4)/m["La"]
        dx4 = (m["K"]*x3 - m["B"]*x4 - self.tau)/m["J"] + self.K4*self._xt4
        # sub-stepped forward Euler for the stiff LC estimator states
        ns = 4; h = Ts/ns; x = self.x.copy()
        for _ in range(ns):
            x1, x2, x3, x4 = x.T
            xt = meas["w"] - x4
            d = np.stack([(u - x2 - c["rL"]*x1)/c["Lf"], (x1 - x3)/c["Cf"],
                          (x2 - m["Ra"]*x3 - m["K"]*x4)/m["La"],
                          (m["K"]*x3 - m["B"]*x4 - self.tau)/m["J"] + self.K4*xt], 1)
            x = x + h*d
        self.dx4 = (x[:, 3] - self.x[:, 3])/Ts
        self.x = x
        self.tau = self.tau + Ts*self._taud

class PIDOB(HybridController):
    """Sensing-matched baseline: PI speed controller + the same current-and-speed load observer (N = 0,
    no wind input) and compensation filter as the proposed design."""
    name = "PI + DOB"
    def __init__(self, Kp, Ki, Ts, n, cfg, Gamma, ell, tau_f, N=0, use_wind=False):
        HinfController.__init__(self, _dummy_K(), Ts, n)
        HybridController.__init__(self, _dummy_K(), Ts, n, cfg, N=N, Gamma=Gamma, ell=ell, tau_f=tau_f, use_wind=use_wind)
        self.Kp = np.broadcast_to(np.asarray(Kp, float), (n,)).copy(); self.Ki = np.broadcast_to(np.asarray(Ki, float), (n,)).copy()
        self.I = np.zeros(n)
    def base(self, e): return self.Kp*e + self.I
    def update(self, e, sat): self.I = np.where(sat, self.I, self.I + self.Ki*self.Ts*e)

def _dummy_K():
    return ct.ss([[-1.0]], [[0.0]], [[0.0]], [[0.0]])

class ADRCFF(ADRCController):
    """Sensing-matched baseline: LADRC + static wind feedforward from the nominal aerodynamic map
    (uses the same anemometer as the proposed design)."""
    name = "LADRC + wind FF"
    def __init__(self, wc, wo, Ts, n, cfg, kff=1.0, tau_f=0.0):
        super().__init__(wc, wo, Ts, n, cfg); self.cfg = cfg; self.kff = kff
        self.ktau = cfg["motor"]["Ra"]/cfg["motor"]["K"]
        # same first-order compensation filter as the proposed design (tau_f tuned within the same budget)
        self.af = np.exp(-Ts/np.maximum(np.asarray(tau_f, float), 1e-12)); self.ffs = None
    def command(self, meas):
        L, dr = self.cfg["load"], self.cfg["drive"]
        TLm = L["cm"]*np.maximum(meas["v"], 0)**2/(dr["Ng"]*dr["eta"]) + L["Tf"]*np.tanh(meas["w"]/L["ws"])
        ff = self.kff*self.ktau*TLm
        self.ffs = ff if self.ffs is None else self.af*self.ffs + (1 - self.af)*ff
        self.ff = self.ffs
        return super().command(meas) + self.ff
    def post(self, meas, sat):
        # the ESO sees only the feedback part of the applied input, so z2 absorbs the feedforward mismatch
        m2 = dict(meas); m2["u_applied"] = meas["u_applied"] - self.ff
        super().post(m2, sat)
