"""Gain gap with split-half difficulty matching (answers the regression-to-the-mean concern of gain_gap.py).

For each problem we bin the original and its perturbation by the BASE model's accuracy on samples 1-8, and
measure the RL gain (RL accuracy minus base accuracy) on samples 9-16 only. The gap is the mean gain on originals
minus on perturbations within bins, weighted by bin size; problem-level (cluster) bootstrap.
Includes the retrained Qwen2.5-1.5B checkpoints, so R1 (originals never trained on) can be compared with R0.

    uv run python bench/gain_gap2.py   -> results/gain_gap_split.json
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"math_p_orig": "orig", "math_p_simple": "simple", "math_p_hard": "hard"}
PAIRS = [("SimpleRL Qwen2.5-Math-7B", "s1_qmath_base", "s1_qmath_rl"), ("SimpleRL Qwen2.5-7B", "s1_qwen7b_base", "s1_qwen7b_rl"),
         ("SimpleRL Llama-3.1-8B", "s1_llama8b_base_all", "s1_llama8b_rl_all"), ("SimpleRL DeepSeek-Math-7B", "s2_ds_base_all", "s2_ds_rl_all"),
         ("Oat-Zero Qwen2.5-Math-7B", "s3_oat_base", "s3_oat_rl"), ("ORZ Qwen2.5-7B", "s3_orz_base", "s3_orz_rl"),
         ("SimpleRL Qwen2.5-14B", "sc_q14_base", "sc_q14_rl"), ("SimpleRL Qwen2.5-32B", "sc_q32_base", "sc_q32_rl"),
         ("SimpleRL Qwen2.5-1.5B (public)", "t1_base", "t1_public_rl"),
         ("Retrained R0 s1 step100", "t1_base", "st_r0_s1_step100"), ("Retrained R0 s2 step60", "t1_base", "st_r0_s2_step60"),
         ("Retrained R1 s1 step100", "t1_base", "st_r1_s1_step100"), ("Retrained R1 s2 step60", "t1_base", "st_r1_s2_step60"),
         ("Retrained R2 step60", "t1_base", "st_r2_s1_step60"), ("Retrained R3 step60", "t1_base", "st_r3_s1_step60")]
BINS = np.array([0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01])


def acc(stem: str) -> dict:
    """(kind, problem number) -> (accuracy on samples 1-8, accuracy on samples 9-16)"""
    n, c = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] in SHORT:
            k, h = (SHORT[r["set"]], r["id"].split("-", 1)[1]), int(r["sample"] >= 8)
            n[k][h] += 1
            c[k][h] += r["correct_srl"]
    return {k: (c[k][0] / max(n[k][0], 1), c[k][1] / max(n[k][1], 1)) for k in n}


def gap(M: np.ndarray) -> float:
    """M rows: [base h1 orig, base h2 orig, rl h2 orig, base h1 pert, base h2 pert, rl h2 pert]"""
    bin_ = np.digitize(np.r_[M[:, 0], M[:, 3]], BINS)
    gain = np.r_[M[:, 2] - M[:, 1], M[:, 5] - M[:, 4]]
    is_o = np.r_[np.ones(len(M), bool), np.zeros(len(M), bool)]
    tot = w = 0.0
    for b in np.unique(bin_):
        o, p = (bin_ == b) & is_o, (bin_ == b) & ~is_o
        if o.any() and p.any():
            k = o.sum() + p.sum()
            tot += k * (gain[o].mean() - gain[p].mean()); w += k
    return tot / w


def main(n_boot: int = 2000):
    rng = np.random.default_rng(0)
    out = {}
    print(f"{'pair':32s} {'pert':6s} {'gain orig':>9s} {'gain pert':>9s} {'gap, split-half matched [CI]':>30s}")
    cache = {}
    for name, b, r in PAIRS:
        B, R = cache.setdefault(b, acc(b)), cache.setdefault(r, acc(r))
        for pert in ("hard", "simple"):
            ids = sorted(i for (s, i) in B if s == "orig" and all((x, i) in D for x in ("orig", pert) for D in (B, R)))
            M = np.array([[B["orig", i][0], B["orig", i][1], R["orig", i][1], B[pert, i][0], B[pert, i][1], R[pert, i][1]] for i in ids])
            g = gap(M)
            bs = [gap(M[rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]
            lo, hi = np.quantile(bs, [.025, .975])
            go, gp = (M[:, 2] - M[:, 1]).mean(), (M[:, 5] - M[:, 4]).mean()
            out[f"{name}|{pert}"] = {"gain_orig": go, "gain_pert": gp, "gap": g, "ci": [lo, hi], "n": len(ids)}
            print(f"{name:32s} {pert:6s} {100 * go:+9.1f} {100 * gp:+9.1f}   {100 * g:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    (ROOT / "results" / "gain_gap_split.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
