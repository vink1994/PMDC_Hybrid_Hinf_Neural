"""Corrected converter-fed PMDC model, wind-to-load-torque map and wind profiles."""
import json, numpy as np

import os
def load_cfg(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")):
    with open(path) as f:
        return json.load(f)

def lin_matrices(cfg, Ra=None, La=None, K=None, J=None, B=None):
    """Averaged linear model x=[iL, vC, ia, w]; u = commanded voltage d*Vin; disturbance T_L."""
    m, c = cfg["motor"], cfg["converter"]
    Ra = m["Ra"] if Ra is None else Ra; La = m["La"] if La is None else La
    K = m["K"] if K is None else K; J = m["J"] if J is None else J; B = m["B"] if B is None else B
    Lf, Cf, rL = c["Lf"], c["Cf"], c["rL"]
    A = np.array([[-rL/Lf, -1/Lf, 0, 0],
                  [1/Cf, 0, -1/Cf, 0],
                  [0, 1/La, -Ra/La, -K/La],
                  [0, 0, K/J, -B/J]])
    Bu = np.array([[1/Lf], [0], [0], [0]])
    E = np.array([[0], [0], [0], [-1/J]])
    C = np.array([[0, 0, 0, 1.0], [0, 0, 1.0, 0]])   # measured: speed, armature current
    return A, Bu, E, C

def plant_rhs(x, d, TL, P, cfg):
    """Vectorised averaged nonlinear model. x:(n,4), d:(n,), TL:(n,), P: dict of (n,) arrays."""
    c = cfg["converter"]
    iL, vC, ia, w = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    diL = (c["Vin"]*d - vC - c["rL"]*iL)/c["Lf"]
    dvC = (iL - ia)/c["Cf"]
    dia = (vC - P["Ra"]*ia - P["K"]*w)/P["La"]          # back-EMF uses K_b * omega
    dw = (P["K"]*ia - P["B"]*w - TL)/P["J"]              # torque balance on the rotor shaft
    return np.stack([diL, dvC, dia, dw], axis=1)

def load_torque(v, w, psi, cfg):
    """Shaft-referred load torque [N m]: aerodynamic pitching moment c_m v^2 (with 3P
    rotational modulation) through gearbox N_g, efficiency eta, plus smooth Coulomb friction."""
    L, dr = cfg["load"], cfg["drive"]
    Maero = L["cm"]*v**2*(1.0 + L["a3p"]*np.sin(3*psi))
    return Maero/(dr["Ng"]*dr["eta"]) + L["Tf"]*np.tanh(w/L["ws"])

def eog(t, cfg):
    """IEC 61400-1 extreme operating gust (class I, turbulence class B) on top of Vhub."""
    W = cfg["wind"]; V = W["Vhub"]; T = W["gust_T"]; t0 = W["gust_t0"]
    sig1 = W["TI"]*(0.75*V + 5.6)
    Lam1 = 0.7*W["zhub"] if W["zhub"] < 60 else 42.0
    Vg = min(1.35*(W["V1"] - V), 3.3*sig1/(1 + 0.1*W["D"]/Lam1))
    tau = t - t0
    g = np.where((tau >= 0) & (tau <= T),
                 -0.37*Vg*np.sin(3*np.pi*tau/T)*(1 - np.cos(2*np.pi*tau/T)), 0.0)
    return g, Vg

def kaimal_turbulence(t, cfg, rng, n):
    """Longitudinal turbulence with Kaimal spectrum, synthesised by spectral superposition."""
    W = cfg["wind"]; V = W["Vhub"]; sig = W["TI"]*(0.75*V + 5.6)
    T = t[-1] - t[0]
    f = np.arange(1.0/T, 5.0, 1.0/T); df = 1.0/T                 # resolvable band [1/T, 5 Hz]
    S = sig**2*4*W["Lk"]/V/(1 + 6*f*W["Lk"]/V)**(5/3)
    amp = np.sqrt(2*S*df)
    ph = rng.uniform(0, 2*np.pi, size=(n, f.size))
    u = np.zeros((n, t.size))
    for k in range(f.size):
        u += amp[k]*np.cos(2*np.pi*f[k]*t[None, :] + ph[:, k:k+1])
    return u
