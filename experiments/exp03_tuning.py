"""Sec. 5.1: equal-budget tuning (64 candidate settings per controller) on
the nominal tuning scenario with cost J = IAE + lambda TV(u).

Each 8 x 8 grid is geometric and contains the manuscript's tuned values,
so the script checks whether the protocol re-selects them.  The selected
values are written to results/tuned.json (the other experiments use the
values of pmdc_hinf/config.py)."""
from common import save_json, write_markdown_table

from dataclasses import replace
import numpy as np

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import (synthesize, pi_controller, ladrc_controller,
                                   hybrid_controller)
from pmdc_hinf.metrics import tuning_cost
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run

K8 = np.arange(-4, 4)   # 8 grid points, the configured value at index 4


def geo(v, ratio):
    return v * ratio ** K8


def search(name, g1, g2, make, sc):
    J = np.full((g1.size, g2.size), np.inf)
    for i, a in enumerate(g1):
        for j, b in enumerate(g2):
            try:
                J[i, j] = tuning_cost(run(make(a, b), sc))
            except Exception as exc:          # synthesis failure etc.
                print(f"  {name}: candidate ({a:.4g}, {b:.4g}) failed: {exc}")
    i, j = np.unravel_index(np.argmin(J), J.shape)
    print(f"{name:10s} best ({g1[i]:.4g}, {g2[j]:.4g})  J = {J[i, j]:.4f}   "
          f"configured ({g1[4]:.4g}, {g2[4]:.4g})  J = {J[4, 4]:.4f}")
    return dict(grid1=g1, grid2=g2, J=J, best=(g1[i], g2[j]), J_best=J[i, j],
                configured=(g1[4], g2[4]), J_configured=J[4, 4])


def main():
    cfg = DEFAULT
    sc = step_load(cfg, noise=True, seed=0)
    res = {}
    res["PI"] = search("PI", geo(cfg.pi.Kp, 1.35), geo(cfg.pi.Ki, 1.5),
                       lambda a, b: pi_controller(a, b), sc)
    ratio0 = cfg.ladrc.omega_o / cfg.ladrc.omega_c
    res["LADRC"] = search("LADRC", geo(cfg.ladrc.omega_c, 1.3), geo(ratio0, 1.25),
                          lambda a, b: ladrc_controller(a, a * b, cfg.plant), sc)

    def hinf(a, b):
        return synthesize(cfg, replace(cfg.hinf, omega_b=a, wu=b)).as_controller()
    res["Hinf"] = search("Hinf", geo(cfg.hinf.omega_b, 1.3), geo(cfg.hinf.wu, 1.3), hinf, sc)

    d = synthesize(cfg)          # backbone of the hybrid loop fixed to the tuned H-inf design

    def est(a, b):
        return hybrid_controller(d, replace(cfg.est, Gamma=a, ell=b))
    res["Estimator"] = search("Estimator", geo(cfg.est.Gamma, 2.0), geo(cfg.est.ell, 1.5), est, sc)

    save_json("tuning.json", res)
    save_json("tuned.json", {k: dict(best=v["best"], J=v["J_best"]) for k, v in res.items()})
    names = {"PI": ("Kp", "Ki"), "LADRC": ("omega_c", "omega_o/omega_c"),
             "Hinf": ("omega_b", "w_u"), "Estimator": ("Gamma", "ell")}
    rows = [(k, f"{names[k][0]}, {names[k][1]}", f"{v['best'][0]:.4g}, {v['best'][1]:.4g}",
             v["J_best"], f"{v['configured'][0]:.4g}, {v['configured'][1]:.4g}", v["J_configured"])
            for k, v in res.items()]
    write_markdown_table("tuning_summary.md",
                         ["Controller", "Parameters", "Selected", "J selected", "Manuscript", "J manuscript"],
                         rows, "Equal-budget tuning (64 candidates each), J = IAE + 0.002 TV(u)")


if __name__ == "__main__":
    main()
