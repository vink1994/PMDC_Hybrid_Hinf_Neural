# Round-2 simulation package (revised manuscript, IJIES 20267933)

This folder holds the complete code and data behind **every number in the Round-2 revised manuscript**. The folders `pmdc_hinf/` and `experiments/` at the repository root reproduce the earlier submission (IJIES 20266546). They are kept unchanged so that both versions can be traced.

All scripts are flat Python modules. Run them from this folder:

```bash
cd round2
pip install -r requirements.txt
python run_round2.py tables     # rebuild tables/RESULTS_ROUND2.md from the archived JSON results (seconds)
python run_round2.py eval       # re-run all evaluations with the archived tuning (about 3-4 h on 2 cores)
python run_round2.py            # also re-run both matched-budget tuning protocols (about 1-2 h more)
pytest -q tests_round2.py       # quick checks (about 1 min)
```

## Files

| File | Content |
|---|---|
| `config.json` | Every benchmark parameter (Table 1 of the manuscript) |
| `model.py` | Averaged converter + PMDC plant, linear matrices, wind-to-load map, IEC EOG, Kaimal turbulence |
| `hinf.py` | S/KS/T mixed-sensitivity synthesis in scaled units (SLICOT SB10AD via python-control), loop maps |
| `synth.py` | H–Δ–F factorisation of the ±20 % physical box (radii and nominal coefficients) |
| `controllers.py` | Sampled controllers: H∞ (Tustin, conditional-integration anti-windup), proposed hybrid (Legendre estimator, observer, projection, saturation, compensation filter, ablation switches), PI, LADRC, **AO-SMC** (Oucheriah & Azad 2026, adapted), **PI + DOB** (same sensors and observer as the proposed loop, N = 0, no wind input), **LADRC + wind feed-forward** (same anemometer, same compensation filter) |
| `sim.py` | Sampled-data closed loop: RK4 at 25 µs, ZOH at 0.1 ms, measurement noise and delay, anemometer lag, current-limit window and duty limit, full-rate metric accumulators |
| `metrics.py`, `common.py` | Metric helpers, nominal parameters, tuning scenario of protocol A |
| `tune2.py` / `tune3.py` | Matched-budget tuning, protocol A / B (160 log-uniform Latin-hypercube candidates per controller, all candidates and costs stored in `results/tuned2.json` / `results/tuned3.json`) |
| `build2.py` | Builds every controller and ablation from the tuning file (`TUNED` environment variable) |
| `eval2.py` | Evaluation blocks E1–E5 (exact scenario, metric and seed definitions in the docstring and below) |
| `pareto2.py` | E6: aggressiveness sweep for the effort/performance trade-off |
| `pwm_check.py` | E7: 20 kHz centre-aligned PWM bridge instead of the averaged converter |
| `analysis2.py`, `mixedmu_lib.py` | Certificate of the **implemented order-4** backbone: generalized-KYP mixed-μ bands over [0, ∞), dense-grid cross-check, physical-box margin, sampled-data (ZOH + Tustin + delay) eigenvalue check, delay margin; exports the return-channel realisation, D/G multipliers and residuals |
| `make_tables.py` | Builds `tables/RESULTS_ROUND2.md` from the JSON results |
| `cert_baselines.py` | Applies the robust-stability analysis to every linear baseline loop (PI, LADRC, H∞ only, PI + DOB and its PI backbone) for both tuning protocols, and cross-checks the proposed backbone (`results/cert_<A|B>_<name>.json`) |
| `make_figs2.py` | Builds Figs. 2–6 of the revised manuscript into `figs/` |
| `analysis_poly2.py` | Routh–Hurwitz analysis, stability maps, return-channel gains and channel norms of the implemented backbone (`results/res_analysis_poly2_HYB.json`) |
| `export_raw.py` | Re-runs the uncertainty tests and exports their raw trajectories (it checks that they reproduce the archived results), plus the turbulence records |
| `results/` | All JSON results, tuning candidates, certificate data (`res_analysis2_HYB.json`: full, implemented and Tustin controller matrices, return-channel realisation, band multipliers D/G and residuals), one stored trajectory per controller for E1/E3 (`traj*.npz`) |
| `results/raw/` | Raw trajectories (1 ms, float32) of **every** run of the uncertainty tests, E2 (33 parameter sets) and E4 (32 corners + gust), for both protocols, plus `turbulence_records.npz` (all tuning and evaluation wind records and reference profiles) |

## Protocols

**Tuning (model selection).** Every controller gets the same budget: 160 candidates, log-uniform Latin-hypercube sampling (scipy `qmc.LatinHypercube`, seeds fixed in the code), cost `J = IAE + 0.002·TV(u)` with `u` the applied averaged converter input `d·V_in`, and one common noise realisation (seed 101). Candidates that diverge or miss the final set-point by more than 5 rad/s are infeasible. The H∞ weights, the estimator gains and the compensation-filter constant of the proposed loop are tuned *jointly* within the same 160. No filter, slew-limiter or gain study outside this budget was used for selection.

- *Protocol A* tunes on the nominal tuning scenario: step 0→30 rad/s at 0.05 s, +0.15 N·m load step at 0.6 s, V = 11 m/s, 1.2 s.
- *Protocol B* tunes on a representative scenario: ramps 0→40→−30 rad/s, +0.15 N·m load step at 1.5 s, and Kaimal turbulence with seed 7. That seed is used only for tuning. The run lasts 4 s.

**Evaluation.** All evaluation scenarios are disjoint from tuning:

| Block | Scenario | Realisations |
|---|---|---|
| E1 | Step 0→40 rad/s at 0.1 s, +0.15 N·m load at 1.0 s, V = 12 m/s, 2 s | 20 noise realisations (seed 1001), identical for every controller (paired) |
| E2 | E1 at the 32 ±20 % corners of (R_a, L_a, K, J, B) + nominal | one common noise realisation (seed 1003) |
| E3 | Pitch-rate profile with ramps between −40 and 80 rad/s, IEC EOG at 1 s + Kaimal turbulence, 12 s | 20 turbulence realisations (seed 2026) + noise (seed 11), paired |
| E4 | E3 at all 32 corners | one common turbulence record |
| E5 | E1 with delay 1, 10, 20, 30, 40, 60 samples (0.1–6 ms) × noise ×1, ×3 | 10 paired realisations (seed 1005) |
| E6 | E3 and E1 for gains scaled by s ∈ {0.5, 0.71, 1, 1.41, 2} | 8 realisations |
| E7 | E1 and E3 with a switched 20 kHz PWM bridge | 5 realisations |

## Metric definitions

Every metric uses the true speed, not the noisy measurement. The sample period is `T_s` = 0.1 ms.

- **Rise time** is the 10 %–90 % time of the step.
- **Overshoot** is `100·max(ω−r)/r` after the step.
- **Recovered corner (E2).** A corner counts as recovered if |ω − 40| < 4 rad/s throughout the last 0.3 s. Otherwise the run is a sustained oscillation, bounded by the actuator limits.
- **Settling and recovery times** are measured on the 5 ms moving average of the error, as the last exit from the ±0.6 rad/s band. Settling uses the window [0.1, 1.0) s and recovery uses [1.0, 2.0) s. A value equal to the window length means the band was never held, for example because of 3P ripple.
- **IAE** is `Σ|e|·T_s` and **ITAE** is `Σ t|e|·T_s` over the same windows, with t restarted at the event.
- **Dip** is `max|e|` after the load step.
- **DRR** is `20·log10(dip/Δω_OL)`. Here Δω_OL = 0.15/(B + K²/(R_a + r_L)) = **34.60 rad/s** is the steady drop of the open loop at fixed duty, including r_L.
- **RMSE** is `sqrt(mean(e²))` over the stated window, accumulated at every sample.
- **Slew** is the rms of `(u[k]−u[k−1])/T_s` of the applied voltage `u = d·V_in`, at every 0.1 ms sample. No decimation is used.
- **Energy** is `Σ|u·i_a|·T_s`.
- **Confidence intervals** are t-based 95 % (`mean ± t₀.₉₇₅,ₙ₋₁·s/√n`). Comparisons between controllers use per-realisation paired differences and a paired t-test.

## Baseline implementations

- **AO-SMC** is the adaptive-observer sliding-mode speed controller of S. Oucheriah and A. Azad, *AIMS Electronics and Electrical Engineering* 10(3):422–445, 2026. It uses a full-order estimator driven by the applied voltage, a speed-error correction gain K4, the load adaptation τ̂̇ = −γ·x̃4 and a sliding surface on the inductor current, V = x̂2 + r_L·x̂1 + L_f·ẋ1* − K_s·σ.
  - *Adaptation needed here.* The original plant has a converter load resistor, and through it the equilibrium map fixes the speed. This plant has no such resistor, so the current reference also needs a speed-error term: x1* = (B·r + τ̂ + k_ω·J·(r − x̂4))/K. Without it the speed is not regulated.
  - *Tuning.* γ, K_s, K4 and k_ω are tuned within the same 160-candidate budget as every other controller.
- **PI + DOB** is the observer and compensation of the proposed loop on a tuned PI backbone. It uses the same sensors (speed and current), an N = 0 basis and no wind input. K_p, K_i, Γ, ℓ and τ_f are tuned jointly.
- **LADRC + wind FF** is the tuned first-order LADRC plus the feed-forward k_τ·T̂_L(V_m, ω_m) from the nominal aerodynamic map. It uses the same anemometer and the same first-order compensation filter, with τ_f tuned. The ESO receives only the feedback part of the applied voltage.
- **Estimator on two backbones.** *backbone only* switches the compensation of the proposed loop off. *PI + Legendre (`PILNN_noW`)* puts the N = 3 Legendre estimator on the PI + DOB backbone with the same gains and exactly the same sensors (speed and current). `PILNN` additionally uses the wind input.
- **Ablations** of the proposed loop keep the same backbone and tuning. *w/o wind* removes V_m from the regressors. *w/o current* replaces the measured current by a model estimate. *w/o adaptation* freezes θ at a least-squares fit of the nominal load map. *N = 0, 1, 5* change the basis order.
- **Implemented backbone.** All H∞ backbones are simulated with the controller that is certified. Controller modes faster than 10⁶ rad/s are residualised (DC-matched) and cancelling pairs are removed (`hinf.implement`). The relative frequency-response error up to the Nyquist frequency is below 5×10⁻⁴.

## Reproducibility notes

- All random numbers are generated by `numpy.random.default_rng(seed)` with the seeds listed above. For the same number of runs, every controller receives the identical noise and turbulence arrays.
- The raw files of the uncertainty tests contain every run. When `export_raw.py` re-simulates the E4 runs, it asserts that the archived RMSE values are reproduced.
- The archived E1/E3 trajectories store the first realisation at 1 ms (E3) or 0.1 ms (E1) resolution. Any other realisation can be regenerated exactly with the seeds.
- Tested with Python 3.13, numpy 2.x, scipy 1.1x, python-control 0.10, slycot 0.6, cvxpy 1.5+ (Clarabel). The scripts use only the standard library besides these packages and run on Linux and Windows.

## Round-3 additions (minor revision)

| File | Content |
|---|---|
| `ktau_check.py` | Sensitivity of the proposed loop to the compensation gain: the implemented approximate gain k_τ = R_a/K = 13.33 V/(N·m) versus the exact fixed-speed DC converter-input gain (R_a + r_L)/K = 14.17 V/(N·m), with unchanged protocol-A tuning, on the E1 and E3 scenarios, seeds and realisations. Run from `results/`: `python ../ktau_check.py` |
| `results/res3_ktau.json` | Its output. Implemented gain: E1 dip 3.769 rad/s, recovery 40 ms, E3 gust-window RMSE 2.035 rad/s. Exact gain: 3.772 rad/s, 140 ms, 2.028 rad/s. The longer recovery time with the exact gain is a band-edge effect, not slower load rejection: the mean 5 ms moving-average error 20–50 ms after the load step is lower (0.65 vs 1.12 rad/s), but the faster return overshoots by up to 0.66 rad/s, just outside the ±0.6 rad/s recovery band (implemented gain: 0.54 rad/s) |

All reported results of the manuscript use the implemented gain 13.33 V/(N·m) (`controllers.py`, `self.ktau = Ra/K`).

The noise statement of Section 5.6 is computed from `results/res2_E5.json` (protocol A) and `results/res3_E5.json` (protocol B). It uses the unrounded mean dips of the seven controllers, at every delay at which all 10 runs recovered with both noise levels. The largest change from noise ×1 to ×3 is 0.027 rad/s under protocol A (tuned PI, 6 ms) and 0.049 rad/s under protocol B (tuned PI, 1 ms: 7.783 → 7.734 rad/s).
