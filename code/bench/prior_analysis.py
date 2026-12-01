"""Analyse the answer-prior probe (gcp/prior.py output).

Per problem: margin_new = logP(orig) - logP(new), margin_ctrl = logP(orig) - logP(control).
For each base/RL pair: mean margins, and the RL - base shift with a problem-level bootstrap CI.
A positive shift means RLVR made the familiar answer relatively more likely, with no reasoning.

    uv run python bench/prior_analysis.py results/gcp/prior
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PAIRS = [("Qwen2.5-Math-7B", "qmath"), ("Qwen2.5-7B", "qwen7b"), ("Llama-3.1-8B", "llama"), ("DeepSeek-Math-7B", "ds")]


def load(path: Path) -> dict:
    """(set, id) -> {cand: logp}"""
    d = defaultdict(dict)
    for line in path.open():
        r = json.loads(line)
        d[(r["set"], r["id"])][r["cand"]] = r["logp"]
    return d


def boot_ci(x: np.ndarray, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), *np.quantile(m, [0.025, 0.975])


def main(root: str):
    root = Path(root)
    print(f"{'pair':17s} {'set':14s} {'n':>4s} {'margin vs new  base -> RL':>27s} {'shift [95% CI]':>22s} "
          f"{'margin vs control base -> RL':>30s} {'shift [95% CI]':>22s} {'P(orig>new) b->r':>17s}")
    summary = {}
    for name, tag in PAIRS:
        if not (root / f"prior_{tag}_rl.jsonl").exists() or not (root / f"prior_{tag}_base.jsonl").exists():
            continue
        B, R = load(root / f"prior_{tag}_base.jsonl"), load(root / f"prior_{tag}_rl.jsonl")
        for s in ("math_p_simple", "math_p_hard", "perturbed (both)", "math_p_orig"):
            sets = ("math_p_simple", "math_p_hard") if s == "perturbed (both)" else (s,)
            keys = [k for k in B if k[0] in sets and k in R]
            line = f"{name:17s} {s:14s} {len(keys):4d} "
            if s != "math_p_orig":
                mb = np.array([B[k]["orig"] - B[k]["new"] for k in keys])
                mr = np.array([R[k]["orig"] - R[k]["new"] for k in keys])
                sh, lo, hi = boot_ci(mr - mb)
                line += f"{mb.mean():+11.2f} -> {mr.mean():+6.2f}   {sh:+6.2f} [{lo:+.2f}, {hi:+.2f}] "
                summary[(name, s, "new")] = (sh, lo, hi)
            else:
                line += " " * 51
            cb = np.array([B[k]["orig"] - B[k]["control"] for k in keys])
            cr = np.array([R[k]["orig"] - R[k]["control"] for k in keys])
            sh, lo, hi = boot_ci(cr - cb)
            line += f"{cb.mean():+13.2f} -> {cr.mean():+6.2f}     {sh:+6.2f} [{lo:+.2f}, {hi:+.2f}]"
            if s != "math_p_orig":
                pb = np.mean([B[k]["orig"] > B[k]["new"] for k in keys])
                pr = np.mean([R[k]["orig"] > R[k]["new"] for k in keys])
                line += f"   {100 * pb:5.1f}% -> {100 * pr:5.1f}%"
            print(line)
        print()
    json.dump({"|".join(k): v for k, v in summary.items()}, open(root / "prior_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/gcp/prior")
