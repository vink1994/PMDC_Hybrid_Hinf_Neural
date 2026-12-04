"""Fast regression tests: model matrices, synthesis, robustness certificate,
estimator properties and one closed-loop run.  Run with ``pytest -q``."""
import sys
from pathlib import Path
from dataclasses import replace
import warnings

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.plant import state_space, open_loop_poles, open_loop_speed_drop
from pmdc_hinf.controllers import synthesize, build_all, hybrid_controller
from pmdc_hinf import robust as rb
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run
from pmdc_hinf.metrics import step_load_metrics


@pytest.fixture(scope="module")
def design():
    return synthesize(DEFAULT)


def test_matrices_eq5():
    A, Bu, E, C = state_space()
    ref = np.array([[-25, -500, 0, 0], [2127.7, 0, -2127.7, 0], [0, 500, -400, -30], [0, 0, 300, -0.5]])
    assert np.allclose(A, ref, atol=0.05)
    assert np.isclose(Bu[0, 0], 500) and np.isclose(E[3, 0], -5000)
    ev = open_loop_poles()
    assert np.isclose(ev.real.max(), -24.4, atol=0.05)
    assert np.isclose(open_loop_speed_drop(0.15), 32.6, atol=0.05)


def test_radii():
    assert np.allclose(rb.radii(DEFAULT.plant), [125.0, 200.0, 15.0, 150.0, 0.25])
    H, F = rb.HF(rb.radii(DEFAULT.plant))
    # H Delta F reproduces the coefficient perturbation of a vertex
    q = DEFAULT.plant.corner((1, -1, 1, -1, 1))
    dA = state_space(q)[0] - state_space()[0]
    delta = (np.array([1 / q.La, -q.Ra / q.La, -q.K / q.La, q.K / q.J, -q.B / q.J]) -
             np.array([500, -400, -30, 300, -0.5])) / rb.radii(DEFAULT.plant)
    assert np.allclose(H @ np.diag(delta) @ F, dA)


def test_synthesis(design):
    assert abs(design.gamma - 2.229) < 0.01
    assert design.K_full.nstates == 6 and design.K_red.nstates == 4
    m = design.margins()
    assert abs(m["gain_margin_dB"] - 26.0) < 0.2
    assert abs(m["phase_margin_deg"] - 75.3) < 0.3
    assert abs(m["delay_margin_s"] - 15.9e-3) < 0.2e-3


def test_mixed_mu_certificate(design):
    Acl, Hc, Fc = rb.return_channel(DEFAULT.plant, design.K_red)
    M = rb.M_of_jw(Acl, Hc, Fc, 52.0)
    mu = rb.MuBound(real=True)(M)
    assert mu < 1.0 and abs(mu - 0.592) < 0.01


def test_routh_vertices(design):
    cp = rb.CharPoly(design.K_full)
    assert all(rb.is_hurwitz(cp(q)) for q in rb.vertices(DEFAULT.plant))
    # the Routh test agrees with the eigenvalues on an unstable point (K x3, J x0.1)
    q = DEFAULT.plant.scaled(K=3.0, J=0.1)
    unstable = rb.decay_and_damping(q, design.K_full)[0] < 0
    assert rb.is_hurwitz(cp(q)) == (not unstable)


def test_estimator_bounds(design):
    """Theorem 1 (i): ||theta_hat|| <= theta_bar and |u_f| <= k_tau T_bar."""
    est = replace(DEFAULT.est, Gamma=50 * DEFAULT.est.Gamma, theta_bar=0.2, T_bar=0.2)
    c = hybrid_controller(design, est)
    sc = step_load(noise=True, t_end=0.8)
    r = run(c, sc)
    ktau = DEFAULT.plant.Ra / DEFAULT.plant.K
    assert np.all(np.abs(r["TLhat"]) <= 0.2 + 1e-12)
    assert np.all(np.abs(r["uf"]) <= ktau * 0.2 + 1e-9)


def test_step_load_table3():
    ctrls = build_all()
    m = step_load_metrics(run(ctrls["Proposed"], step_load(noise=True, seed=0)))
    assert m["dip"] < 3.5 and m["recovery_ms"] < 30 and m["overshoot_pct"] < 2
    m_h = step_load_metrics(run(ctrls["Hinf"], step_load(noise=True, seed=0)))
    assert m_h["recovery_ms"] > 500           # retained mechanical pole
