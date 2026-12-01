"""Fresh problems vs MATH-P-Simple: original answer and the base model's modal other wrong answer, scored on
held-out samples, overall and within strata of base accuracy on the perturbed problem (difficulty matching).

The modal answer is chosen on base samples 1-8 and scored on samples 9-16 of both models; difficulty strata use
base accuracy on samples 1-8 as well, so neither selection leaks into the scored half. Cluster bootstrap over problems.

    uv run python bench/fresh_controls.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fresh import PAIRS, eq  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STRATA = [(0, 0), (1, 3), (4, 8)]  # base correct in samples 1-8: none, some, most


def load(stem, pert_set):
    d = defaultdict(list)
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] == pert_set:
            d[r["id"]].append(r)
    return {i: sorted(v, key=lambda r: r["sample"]) for i, v in d.items()}


def per_problem(B, R, orig):
    """problem -> (stratum, [base n, orig, modal], [rl n, orig, modal]) on samples 9-16"""
    out = {}
    for i, rs in B.items():
        if i not in R or i not in orig:
            continue
        first = rs[:8]
        cnt = Counter(r["pred_srl"] for r in first if r.get("pred_srl") and not r["correct_srl"] and not eq(r["pred_srl"], orig[i]))
        modal = cnt.most_common(1)[0][0] if cnt else None
        k = sum(r["correct_srl"] for r in first)
        s = next(j for j, (lo, hi) in enumerate(STRATA) if lo <= k <= hi)
        row = []
        for x in (rs[8:], R[i][8:]):
            o = sum((not r["correct_srl"]) and r.get("pred_srl") is not None and eq(r["pred_srl"], orig[i]) for r in x)
            m = sum(modal is not None and (not r["correct_srl"]) and r.get("pred_srl") is not None and eq(r["pred_srl"], modal) for r in x)
            row.append([len(x), o, m])
        out[i] = (s, *row)
    return out


def stats(P, rng, strata=None, n_boot=2000):
    ids = [i for i, v in P.items() if strata is None or v[0] in strata]
    a = np.array([P[i][1] + P[i][2] for i in ids], float)  # bn bo bm rn ro rm

    def f(k):
        s = a[k].sum(0)
        lo = np.log(max(s[4], .5) / s[3]) - np.log(max(s[1], .5) / s[0])
        lm = np.log(max(s[5], .5) / s[3]) - np.log(max(s[2], .5) / s[0])
        return lo, lm, lo - lm
    est = f(np.arange(len(ids)))
    bs = np.array([f(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)])
    return est, bs, len(ids), a.sum(0)


def main():
    probs = {}
    for fn in ("eval_sets.jsonl", "eval_sets_fresh.jsonl"):
        probs.update({p["id"]: p for p in map(json.loads, (ROOT / "data" / fn).open())})
    orig = {i: str(p["orig_answer"]) for i, p in probs.items() if p.get("orig_answer") and p["set"] in ("fresh_pert", "math_p_simple")}
    rng = np.random.default_rng(0)
    out = {}
    e = lambda x: f"x{np.exp(x):.2f}"
    ci = lambda b: f"[{np.exp(np.quantile(b, .025)):.2f},{np.exp(np.quantile(b, .975)):.2f}]"
    for name, fb, fr, mb, mr in PAIRS:
        if not (ROOT / "results" / "samples" / f"{fr}.jsonl").exists():
            continue
        res = {}
        print(f"== {name}")
        for label, b, r, st in (("fresh", fb, fr, "fresh_pert"), ("MATH-P-Simple", mb, mr, "math_p_simple")):
            P = per_problem(load(b, st), load(r, st), orig)
            res[label] = {}
            for sname, strata in (("all", None), ("base solves 0/8", {0}), ("base solves 1-8/8", {1, 2})):
                est, bs, n, s = stats(P, rng, strata)
                res[label][sname] = {"n": n, "orig": est[0], "modal": est[1], "excess": est[2],
                                     "ci": {k: np.quantile(bs[:, j], [.025, .975]).tolist() for j, k in enumerate(("orig", "modal", "excess"))},
                                     "counts": s.tolist()}
                print(f"  {label:14s} {sname:18s} n={n:3d}  orig {e(est[0])} {ci(bs[:, 0])} ({int(s[1])}->{int(s[4])})  "
                      f"modal {e(est[1])} {ci(bs[:, 1])} ({int(s[2])}->{int(s[5])})  excess {e(est[2])} {ci(bs[:, 2])}")
        out[name] = res
    (ROOT / "results" / "fresh_controls.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
