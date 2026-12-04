"""Sec. 5.6 and Table 8: IAE of the tuning scenario versus measurement delay
for nominal and three times nominal sensor noise."""
from common import ORDER, LABEL, save_json, write_markdown_table

import numpy as np

from pmdc_hinf.config import DEFAULT
from pmdc_hinf.controllers import build_all
from pmdc_hinf.metrics import step_load_metrics
from pmdc_hinf.scenarios import step_load
from pmdc_hinf.simulate import run

DELAYS_MS = (0.1, 1.0, 2.0, 4.0, 6.0, 8.0)


def unstable(res):
    """Diverged, or a sustained oscillation in the last 0.3 s."""
    if not res.stable:
        return True
    t, e = res["t"], res["r"] - res["w"]
    return bool(np.max(np.abs(e[t > t[-1] - 0.3])) > 5.0)


def main():
    cfg = DEFAULT
    ctrls = build_all(cfg)
    sc = step_load(cfg, noise=True, seed=0, t_end=1.5)
    out = {}
    cases = [(1.0, True), (3.0, True), (1.0, False)]
    for gscale, dcur in cases:
        tag = f"noise_x{int(gscale)}" + ("" if dcur else "_speed_delay_only")
        tab = {}
        for k in ORDER:
            row = []
            for dms in DELAYS_MS:
                nd = int(round(dms * 1e-3 / cfg.sim.Ts))
                r = run(ctrls[k], sc, n_delay=nd, noise_scale=gscale, delay_current=dcur)
                row.append(np.inf if unstable(r) else step_load_metrics(r, t_end=1.2)["iae_total"])
            tab[k] = row
            print(f"{tag:28s} {LABEL[k]:12s} " + " ".join("   x  " if not np.isfinite(v) else f"{v:6.2f}" for v in row))
        out[tag] = tab
        what = "speed, current and wind" if dcur else "speed and wind only (current: 1 sample)"
        write_markdown_table(f"table8_{tag}.md",
                             ["Controller"] + [f"{d} ms" for d in DELAYS_MS],
                             [[LABEL[k]] + tab[k] for k in ORDER],
                             f"Table 8. IAE [rad] vs delay on {what}, noise x{int(gscale)} (× = unstable)")
    save_json("table8_delay_noise.json", dict(delays_ms=DELAYS_MS, **out))


if __name__ == "__main__":
    main()
