"""Sec. 4.4: operation count of the discrete implementation (per 0.1 ms
sample) as a function of the basis order N, and the estimator memory."""
from common import save_json, write_markdown_table

from pmdc_hinf.config import DEFAULT


def backbone_macs(n: int) -> int:
    """x+ = Ak x + Bk e (n^2 + n MACs), u = Ck x + Dk e (n + 1 MACs)."""
    return n * n + 2 * n + 1


def estimator_flops(N: int) -> int:
    """Floating-point operations of one estimator step (Eqs. 16-22):
    normalisation and saturation of 2 regressors (6), Legendre recursion for
    2 variables (5 per order >= 2 each), p basis products, inner product (2p),
    output saturation (2), observer (8), weight update (3p), norm (2p) and
    projection scaling (p), compensation gain (1), filter (3)."""
    p = (N + 1) * (N + 2) // 2
    return 6 + 10 * max(N - 1, 0) + p + 2 * p + 2 + 8 + 3 * p + 2 * p + p + 1 + 3


def main():
    Ts = DEFAULT.sim.Ts
    n = 4
    limits = 12          # error, current-limit window, duty limit, anti-windup test
    rows, out = [], {}
    for N in range(1, 6):
        p = (N + 1) * (N + 2) // 2
        tot = backbone_macs(n) + estimator_flops(N) + limits
        out[N] = dict(p=p, backbone=backbone_macs(n), estimator=estimator_flops(N), total=tot,
                      mflops=tot / Ts / 1e6, memory_states=p + 2)
        rows.append([N, p, backbone_macs(n), estimator_flops(N), tot, tot / Ts / 1e6, p + 2])
    save_json("compute_load.json", out)
    write_markdown_table("compute_load.md",
                         ["N", "p", "Backbone MACs", "Estimator flops (+1 sqrt)", "Total ops / sample",
                          "MFLOP/s at 10 kHz", "Estimator states"], rows,
                         "Computational load per 0.1 ms sample (order-4 backbone)")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
