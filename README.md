# PMDC_Hybrid_Hinf_Neural

This repository holds the simulation package for the manuscript

> **Hybrid H∞ Robust and Neural Adaptive Disturbance Compensation Control for PMDC Motor in Wind Turbine Applications**
> Yogitha S K, Sreenath K, Nasreen Taj M, Sunil T D. *International Journal of Intelligent Engineering and Systems* (revised manuscript).

> **Round 2 (revised manuscript, IJIES 20267933).** Every number in the Round-2 revised manuscript comes from the package in [`round2/`](round2/README.md). That package has matched 160-candidate tuning budgets for all seven controllers, tuning and evaluation scenarios kept separate, sensor-matched baselines (AO-SMC 2026, PI + DOB, LADRC + wind feed-forward), ablations, paired confidence intervals, a continuous-frequency (generalized-KYP) mixed-μ certificate of the *implemented* reduced backbone, a sampled-data and delay check, and a 20 kHz PWM check. Its tables are in [`round2/tables/RESULTS_ROUND2.md`](round2/tables/RESULTS_ROUND2.md). The folders `pmdc_hinf/` and `experiments/` below reproduce the earlier submission (IJIES 20266546) and are kept unchanged for traceability. The section "Reproduction status" refers to that earlier submission only.

The package models a converter-fed PMDC pitch actuator. It synthesises the mixed-sensitivity H∞ speed controller and certifies it with a mixed-μ upper bound and a Routh–Hurwitz analysis. It also implements the Legendre-basis adaptive load-torque estimator with its compensation filter, and it reproduces every table and figure of the simulation study (Sections 2–5).

```
pmdc_hinf/            core package
  config.py           Table 1: every parameter of the benchmark (single configuration file)
  plant.py            Eqs. (1)-(7): motor, buck stage, linear model, wind-to-load map
  wind.py             Eqs. (8)-(9): IEC 61400-1 EOG and Kaimal turbulence
  controllers.py      Eqs. (10)-(11): S/KS/T synthesis (SLICOT SB10AD), reduction, Tustin; PI, LADRC, hybrid
  robust.py           Eqs. (12)-(15): H-Δ-F factorisation, M(s), complex/mixed-μ LMI, quadratic stability, Routh
  simulate.py         Eqs. (16)-(22): sampled-data closed loop (RK4 25 µs, ZOH 0.1 ms, noise, delay, limits,
                      anti-windup, Legendre estimator, projection, compensation filter / slew limiter); numba
  scenarios.py        step/load, gust-rejection and pitch-rate-profile scenarios
  metrics.py          overshoot, rise, settling, IAE, dip, recovery, DRR, energy, slew, RMSE, 95 % CI
experiments/          one script per section / table / figure
run_all.py            runs all experiments (≈ 5 min with numba)
tests/                pytest regression tests (≈ 2 s)
results/, figures/    generated output (committed so the reported numbers can be checked)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`slycot` provides SLICOT SB10AD for the H∞ synthesis. If pip cannot build it on Windows, install it with `conda install -c conda-forge slycot`. `numba` is optional. Without it the simulator still runs, but about 100 times slower.

Tested with Python 3.13, numpy 2.5, scipy 1.18, python-control 0.10.2, slycot, cvxpy 1.9 (Clarabel), numba 0.68 and matplotlib 3.11.

## Usage

```bash
python run_all.py                  # every experiment, writes results/ and figures/
python run_all.py exp04 exp05      # selected experiments only
PMDC_QUICK=1 python run_all.py     # reduced Monte Carlo sizes (smoke test)
pytest -q                          # regression tests
```

| Script | Manuscript | Output |
|---|---|---|
| `exp01_synthesis.py` | Sec. 3.1, 4.2, Theorem 1 | `synthesis.json`, `controller_matrices.npz` (full, reduced and Tustin controllers) |
| `exp02_robust_stability.py` | Sec. 3.2–3.3, Table 2, Fig. 2 | `table2_robust_stability.md`, `fig2_robust_stability.png` |
| `exp03_tuning.py` | Sec. 5.1 equal-budget tuning | `tuning_summary.md`, `tuned.json` |
| `exp04_step_load.py` | Sec. 5.2, Table 3, Fig. 3 | `table3_step_load.md`, `fig3_step_load.png` |
| `exp05_parameter_corners.py` | Sec. 5.3, Table 4, Fig. 4 | `table4_corners.md`, `fig4_parameter_corners.png` |
| `exp06_wind.py` | Sec. 5.4, Tables 5–6, Fig. 5 | `table5_wind.md`, `table6_wind_corners.md`, `fig5_gust_rejection.png` |
| `exp07_ablation_filter.py` | Sec. 5.5, Table 7, Fig. 6 | `table7_filter_study.md`, `fig6_order_gain.png` |
| `exp08_delay_noise.py` | Sec. 5.6, Table 8 | `table8_*.md` |
| `exp09_compute_load.py` | Sec. 4.4 | `compute_load.md` |

Minimal use of the API:

```python
from pmdc_hinf.controllers import build_all
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run
from pmdc_hinf.metrics import step_load_metrics

ctrls = build_all()                                  # PI, LADRC, Hinf, Proposed (values of config.py)
res = run(ctrls["Proposed"], step_load(noise=True))
print(step_load_metrics(res)["dip"])                  # speed dip after the 0.15 N m load step
```

## Implementation notes

* **Synthesis** is done in scaled units: input 24 V, speed 100 rad/s and time 1 ms. ω_b and ω_T are in rad/s, and w_u is in scaled units. The controller is returned in physical units. Modes that cancel a controller zero are truncated. Modes faster than 10⁶ rad/s are residualised, which leaves the order-4 controller that is discretised by Tustin at T_s.
* **Robustness.** The Routh–Hurwitz test uses the order-6 controller, which gives the degree-10 polynomial. The polynomial coefficients come from polynomial determinants, not eigenvalues. The mixed-μ bound solves LMI (14) at each frequency through its real 2n×2n embedding, by bisection with Clarabel.
* **Anti-windup.** PI and H∞ freeze their integrating states when the current-limit window or the duty limit is active and the error drives further into saturation. The LADRC observer is driven by the applied, saturated voltage.
* **Slew rate.** Table 3 reports the rms slew of the applied voltage at the 0.1 ms sample rate over the load window. The wind tables (5–7) report the rms slew of the 1 ms block-averaged voltage, which is not dominated by per-sample sensor noise. Both are stored in the JSON files.
* **Pitch-rate profile.** The exact profile of Sec. 5.4 is not given in the manuscript. `scenarios.PROFILE` defines ramps between −40 and 80 rad/s.
* **Measurement delay.** `SimParams.delay_current` selects whether the delay study delays the current channel as well as the speed channel (the default, as written in Sec. 5.1).

## Reproduction status (Round-1 code vs. Round-1 manuscript, IJIES 20266546)

| Quantity | Manuscript | This code |
|---|---|---|
| γ (mixed sensitivity) | 2.229 | 2.228 |
| K(s) poles | −1.38e8, −2e4, −323.6, −105.8 ± j1454.8, −0.175 | −1.27e9, −2e4, −323.6, −105.8 ± j1454.8, −0.175 |
| GM / PM / crossover / delay margin | 26.0 dB / 75.3° / 82.7 rad/s / 15.9 ms | 26.0 dB / 75.3° / 82.7 rad/s / 15.9 ms |
| ‖M‖∞ / complex μ / mixed μ | 1.62 / 1.36 / 0.592 @ 52 rad/s | 1.63 / 1.36 / 0.592 @ 55 rad/s (grid) |
| Worst max Re λ, min damping | −19.9 s⁻¹, 0.047 | −19.9 s⁻¹, 0.047 |
| Uniform box boundary | ±90 % | ±84 % (sampling-based, seed-dependent) |
| Quadratic stability | infeasible | no common Lyapunov matrix with a non-negligible decay margin |
| Sec. 4.2 gains T_L→e, DC / 3P | 0.473→0.028 / 52.6→9.3; ‖G_eT‖=55.3, ‖G_ec‖=3.80 | identical |
| Table 3 dip PI / LADRC / H∞ / Prop. | 5.49 / 4.27 / 6.40 / 3.23 | 5.44 / 4.18 / 6.35 / 3.18 |
| Table 3 recovery | 56 / 55 / 586 / 21 ms | 56 / 43 / 586 / 22 ms |
| Table 4 worst IAE PI / LADRC / H∞ / Prop. | 1.541 / 4.419 / 2.536 / 1.190 | 1.540 / **1.964** / 2.536 / 1.192 |
| Table 5 gust RMSE | 0.417 / 0.180 / 0.874 / 0.236 | 0.412 / 0.177 / 0.861 / 0.237 |
| Table 6 worst gust RMSE | 0.711 / 0.279 / 1.356 / 0.420 | 0.702 / 0.276 / 1.337 / 0.418 |
| Table 7 gust RMSE, τ_f = 0 … 10 ms | 0.214 … 0.441 | 0.214 … 0.439; adopted τ_f = 1 ms for λ = 0.3, 0.5 |
| Table 8, proposed loop | unstable at 6 ms | stable to 8 ms with the current delayed; unstable at 6 ms with the speed delayed only |

The remaining differences come from details that the manuscript leaves open: the LADRC discretisation, the pitch-rate profile, the slew definition in Tables 5–7 and the delayed channels in Table 8.

## Data availability

The plant and converter model, uncertainty configuration, synthesis script and controller matrices, estimator configuration, solver settings, wind and reference profiles, figure scripts and result data are all in this repository. Raw trajectories can be regenerated with `run_all.py`.
