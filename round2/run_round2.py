"""Reproduces every Round-2 result of the revised manuscript (IJIES 20267933), in order.
usage:  python run_round2.py                 # everything (several hours on 2 cores)
        python run_round2.py eval            # skip tuning, reuse results/tuned2.json and tuned3.json
        python run_round2.py tables          # only rebuild the markdown tables from the JSON results
Every script runs with results/ as its working directory, so all JSON results, tuning files and trajectories
are read from and written to results/ (the archived files are overwritten by a re-run)."""
import os, sys, subprocess
PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
MAIN = ["PI", "ADRC", "HINF", "AOSMC", "PIDOB", "ADRCFF", "HYB"]
ABL = ["HYB_noC", "HYB_noW", "HYB_noI", "HYB_noA", "HYB_N0", "HYB_N1", "HYB_N5", "PILNN_noW", "PILNN"]
def run(args, **env):
    e = dict(os.environ); e.update(env); e["PYTHONPATH"] = HERE + os.pathsep + e.get("PYTHONPATH", "")
    print(">>", " ".join(args), env or "", flush=True)
    subprocess.run([PY, os.path.join(HERE, args[0])] + args[1:], check=True, env=e, cwd=RES)
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode == "all":
    run(["tune2.py"])                                   # protocol A: 160 LHS candidates per controller
    run(["tune3.py"])                                   # protocol B: same budget, representative tuning scenario
if mode in ("all", "eval"):
    run(["analysis2.py", "tuned2.json", "HYB"])         # certificate of the implemented backbone
    run(["cert_baselines.py", "tuned2.json", "A", "HYB", "PI", "ADRC", "HINF", "PIDOB", "PIDOB_PI"])   # same analysis for the baselines
    run(["cert_baselines.py", "tuned3.json", "B", "PI", "ADRC", "PIDOB", "PIDOB_PI"])
    for b in ["E1", "E2", "E3", "E4", "E5"]:
        run(["eval2.py", b] + MAIN + ABL)                                           # protocol A
        run(["eval2.py", b] + [k for k in MAIN if k != "HYB"] + ["PILNN_noW", "PILNN"], TUNED="tuned3.json", RES="res3")  # protocol B
    run(["pareto2.py"] + MAIN)
    run(["pareto2.py"] + [k for k in MAIN if k not in ("HYB", "HINF")], TUNED="tuned3.json", RES="res3")
    run(["pwm_check.py"] + MAIN)
run(["make_tables.py", os.path.join(HERE, "tables")])
