"""Run every experiment of the paper in order.

    python run_all.py            # full study (~6 min on a laptop with numba)
    PMDC_QUICK=1 python run_all.py   # reduced Monte Carlo sizes (smoke test)
"""
import runpy
import sys
import time
from pathlib import Path

EXPERIMENTS = [
    "exp01_synthesis.py",            # Sec. 3.1, 4.2, Theorem 1 gains
    "exp02_robust_stability.py",     # Sec. 3.2-3.3, Table 2, Fig. 2
    "exp03_tuning.py",               # Sec. 5.1 equal-budget tuning
    "exp04_step_load.py",            # Sec. 5.2, Table 3, Fig. 3
    "exp05_parameter_corners.py",    # Sec. 5.3, Table 4, Fig. 4
    "exp06_wind.py",                 # Sec. 5.4, Tables 5-6, Fig. 5
    "exp07_ablation_filter.py",      # Sec. 5.5, Table 7, Fig. 6
    "exp08_delay_noise.py",          # Sec. 5.6, Table 8
    "exp09_compute_load.py",         # Sec. 4.4
]

if __name__ == "__main__":
    exp_dir = Path(__file__).resolve().parent / "experiments"
    sys.path.insert(0, str(exp_dir))
    only = sys.argv[1:]
    for name in EXPERIMENTS:
        if only and not any(o in name for o in only):
            continue
        print("\n" + "=" * 78 + f"\n{name}\n" + "=" * 78)
        t0 = time.time()
        runpy.run_path(str(exp_dir / name), run_name="__main__")
        print(f"--- {name} finished in {time.time() - t0:.1f} s")
