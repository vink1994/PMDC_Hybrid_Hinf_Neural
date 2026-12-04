"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

ORDER = ("PI", "LADRC", "Hinf", "Proposed")
LABEL = {"PI": "Tuned PI", "LADRC": "Tuned LADRC", "Hinf": "H∞ only", "Proposed": "Proposed"}
COLOR = {"PI": "#4C72B0", "LADRC": "#DD8452", "Hinf": "#8C8C8C", "Proposed": "#C44E52"}

QUICK = os.environ.get("PMDC_QUICK", "0") == "1"   # fewer Monte Carlo trials for smoke tests


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def save_json(name: str, obj) -> Path:
    path = RESULTS / name
    path.write_text(json.dumps(_clean(obj), indent=2))
    print(f"[saved] {path.relative_to(ROOT)}")
    return path


def print_table(title, header, rows, fmt="{:>10}"):
    print("\n" + title)
    print(" ".join(f"{h:>12}" for h in header))
    for r in rows:
        print(" ".join(f"{v:>12.4g}" if isinstance(v, (int, float, np.floating)) else f"{str(v):>12}"
                       for v in r))


def write_markdown_table(name, header, rows, title=None):
    lines = []
    if title:
        lines += [f"### {title}", ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("×" if not np.isfinite(v) else f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    path = RESULTS / name
    path.write_text("\n".join(lines) + "\n")
    print(f"[saved] {path.relative_to(ROOT)}")


def savefig(fig, name):
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"[saved] {path.relative_to(ROOT)}")
