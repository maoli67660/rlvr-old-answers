"""Does RLVR's amplification of original-answer regurgitation depend on problem difficulty?

For each matched pair (MATH-Perturb, SimpleRL grading) and pooled over pairs:
  A. P-Simple vs P-Hard;
  B. strata by the BASE model's pass rate on the perturbed problem itself;
  C. strata by whether the BASE model solves the corresponding original problem.
Rates are among incorrect responses; CIs bootstrap problems (pooled: pair x problem units).

    uv run python bench/difficulty.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAIRS = [("Qwen-Math-7B", "s1_qmath_base", "s1_qmath_rl"), ("Qwen-7B", "s1_qwen7b_base", "s1_qwen7b_rl"),
         ("Llama-3.1-8B", "s1_llama8b_base_all", "s1_llama8b_rl_all"),
         ("DeepSeek-Math", "s2_ds_base_all", "s2_ds_rl_all")]


def load(stem):
    """(set, problem_id) -> [n, correct, wrong, hits]"""
    d = defaultdict(lambda: [0, 0, 0, 0])
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        k = (r["set"], r["id"].split("-", 1)[1])
        d[k][0] += 1
        d[k][1] += r["correct_srl"]
        d[k][2] += not r["correct_srl"]
        d[k][3] += bool(r.get("orig_answer_hit_srl"))
    return d


def ratio_ci(units, n_boot=4000, seed=0):
    """units: list of (base_wrong, base_hits, rl_wrong, rl_hits)."""
    U = np.array(units, float)
    f = lambda X: (X[:, 3].sum() / X[:, 2].sum()) / (X[:, 1].sum() / X[:, 0].sum()) if X[:, 1].sum() > 0 else np.nan
    rng = np.random.default_rng(seed)
    bs = [f(U[rng.integers(0, len(U), len(U))]) for _ in range(n_boot)]
    rb, rr = U[:, 1].sum() / max(U[:, 0].sum(), 1), U[:, 3].sum() / max(U[:, 2].sum(), 1)
    return len(U), 100 * rb, 100 * rr, f(U), *np.nanquantile(bs, [0.025, 0.975])


def main():
    strata = defaultdict(list)  # (pair, stratum) -> units
    for name, b, r in PAIRS:
        B, R = load(b), load(r)
        for (s, pid), vb in B.items():
            if s not in ("math_p_simple", "math_p_hard") or (s, pid) not in R:
                continue
            vr = R[(s, pid)]
            unit = (vb[2], vb[3], vr[2], vr[3])
            p_pert = vb[1] / vb[0]
            orig = B.get(("math_p_orig", pid))
            keys = ["all", "A: " + ("P-Hard" if s == "math_p_hard" else "P-Simple"),
                    "B: base never solves" if p_pert == 0 else "B: base solves <50%" if p_pert < 0.5 else "B: base solves >=50%"]
            if orig:
                keys.append("C: base solves original" if orig[1] / orig[0] >= 0.5 else "C: base fails original")
            for k in keys:
                strata[(name, k)].append(unit)
                strata[("POOLED", k)].append(unit)
    order = ["all", "A: P-Simple", "A: P-Hard", "B: base never solves", "B: base solves <50%", "B: base solves >=50%",
             "C: base fails original", "C: base solves original"]
    for name in [p[0] for p in PAIRS] + ["POOLED"]:
        print(f"\n== {name}")
        print(f"{'stratum':26s} {'n':>5s} {'base hit/wrong':>15s} {'rl hit/wrong':>13s} {'ratio [95% CI]':>22s}")
        for k in order:
            u = strata.get((name, k))
            if not u:
                continue
            n, rb, rr, ratio, lo, hi = ratio_ci(u)
            print(f"{k:26s} {n:5d} {rb:14.2f}% {rr:12.2f}%   x{ratio:.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
