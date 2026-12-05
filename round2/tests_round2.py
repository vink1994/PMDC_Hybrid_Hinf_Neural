"""Quick consistency checks of the Round-2 package (pytest -q tests_round2.py, about 1 min)."""
import json, os, sys, numpy as np, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.join(HERE, "results"))
from common import cfg, Ts, nominal_P

def test_open_loop_drop():
    m, c = cfg["motor"], cfg["converter"]
    d = 0.15/(m["B"] + m["K"]**2/(m["Ra"] + c["rL"]))
    assert abs(d - 34.60) < 0.01

@pytest.mark.parametrize("f", ["tuned2.json", "tuned3.json"])
def test_matched_budget(f):
    T = json.load(open(f))
    for k in ["PI", "ADRC", "HINF", "AOSMC", "PIDOB", "ADRCFF", "HYB"]:
        assert len(T[k]["candidates"]) == 160, k

def test_legendre_bounded():
    import controllers as C
    xi = np.random.default_rng(0).uniform(-1, 1, (500, 2))
    phi = C.legendre_basis(xi, 3)
    assert phi.shape == (500, 10) and np.abs(phi).max() <= 1 + 1e-12

def test_implemented_backbone_and_short_run():
    import os; os.environ["TUNED"] = "tuned2.json"
    import importlib, build2, sim, eval2; importlib.reload(build2)
    n = 2; Tsim, r, v, ext = eval2.scen_E1(n, Tsim=1.3, td=0.8)
    o = sim.simulate(cfg, build2.make("HYB", n), r, v, nominal_P(n), Tsim, seeds=1, noise=True, extra_TL=ext, store_every=10)
    assert np.all(np.isfinite(o["w"])) and abs(o["w"][0, -1] - 40) < 3
