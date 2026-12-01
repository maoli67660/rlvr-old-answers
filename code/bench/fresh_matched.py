"""Difficulty-matched sensitivity analysis for fresh problems vs MATH-P-Simple (asked for by mock review 4, P0).

Fixed before looking at the result: for each pair, every perturbed problem is binned by the base model's accuracy
on samples 1-8 of it, with the bins of the gain gap (bench/gain_gap.py: 0, 1/8, 2-3/8, 4/8, 5-6/8, 7/8, 8/8).
Fresh problems are reweighted so that their bin distribution matches MATH-P-Simple's; bins present in only one
set are dropped from both. The two quantities of robust_stats.joint_fresh are then recomputed on samples 9-16:
the original-answer share ratio (RLVR/base) and the excess against the held-out modal wrong answer, each as the
fresh/MATH ratio, pooled as the equal-weight mean of the seven pairs' log effects. Bin weights are recomputed in
every bootstrap draw (fresh and MATH problems resampled independently, each jointly across pairs).

    uv run python bench/fresh_matched.py   -> results/fresh_matched.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh_controls as FC  # noqa: E402
from fresh import PAIRS as FRESH_PAIRS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "fresh_matched.json"
BIN_OF = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 4, 6: 4, 7: 5, 8: 6}  # base correct in samples 1-8 -> gain-gap bin
NB = 7


def arrays(pairs, orig):
    """(name, set) -> per-problem counts [bn bo bm rn ro rm] and bin (-1 if the pair lacks the problem)"""
    data, bins = {}, {}
    for name, fb, fr, mb, mr in pairs:
        for lab, b, r, st in (("fresh", fb, fr, "fresh_pert"), ("math", mb, mr, "math_p_simple")):
            B = FC.load(b, st)
            P = FC.per_problem(B, FC.load(r, st), orig)
            data[(name, lab)] = P
            bins[(name, lab)] = {i: BIN_OF[sum(x["correct_srl"] for x in B[i][:8])] for i in P}
    ids = {lab: sorted(set.union(*[set(data[(n, lab)]) for n, *_ in pairs])) for lab in ("fresh", "math")}
    A, Bn = {}, {}
    for (name, lab), P in data.items():
        a, bn = np.zeros((len(ids[lab]), 6)), -np.ones(len(ids[lab]), int)
        for j, i in enumerate(ids[lab]):
            if i in P:
                a[j], bn[j] = P[i][1] + P[i][2], bins[(name, lab)][i]
        A[(name, lab)], Bn[(name, lab)] = a, bn
    return A, Bn, ids


def eff(s):
    lo = np.log(max(s[4], .5) / s[3]) - np.log(max(s[1], .5) / s[0])
    lm = np.log(max(s[5], .5) / s[3]) - np.log(max(s[2], .5) / s[0])
    return lo, lo - lm


def matched(af, bf, am, bm):
    """weighted fresh and common-support MATH effects for one pair on one draw; also problems kept"""
    nf = np.bincount(bf[bf >= 0], minlength=NB).astype(float)
    nm = np.bincount(bm[bm >= 0], minlength=NB).astype(float)
    common = (nf > 0) & (nm > 0)
    w_bin = np.where(common, (nm / nm[common].sum()) / np.where(nf > 0, nf / nf[common].sum(), 1), 0)
    wf = np.where(bf >= 0, w_bin[np.clip(bf, 0, None)], 0)
    wm = np.where(bm >= 0, common[np.clip(bm, 0, None)], 0).astype(float)
    return eff((af * wf[:, None]).sum(0)), eff((am * wm[:, None]).sum(0)), int((wf > 0).sum()), int((wm > 0).sum())


def main(n_boot=4000):
    probs = {}
    for fn in ("eval_sets.jsonl", "eval_sets_fresh.jsonl"):
        probs.update({p["id"]: p for p in map(json.loads, (ROOT / "data" / fn).open())})
    orig = {i: str(p["orig_answer"]) for i, p in probs.items() if p.get("orig_answer") and p["set"] in ("fresh_pert", "math_p_simple")}
    pairs = [p for p in FRESH_PAIRS if "R1" not in p[0] and "public" not in p[0]
             and (ROOT / "results" / "samples" / f"{p[2]}.jsonl").exists()]  # the seven pairs of joint_fresh
    A, Bn, ids = arrays(pairs, orig)
    names = [n for n, *_ in pairs]

    def stat(kf, km, keep=None):
        rows = []
        for n in names:
            f, m, kf_n, km_n = matched(A[(n, "fresh")][kf], Bn[(n, "fresh")][kf], A[(n, "math")][km], Bn[(n, "math")][km])
            rows.append([m[0], f[0], f[0] - m[0], m[1], f[1], f[1] - m[1]])
            if keep is not None:
                keep[n] = {"fresh_kept": kf_n, "fresh_n": int((Bn[(n, "fresh")] >= 0).sum()),
                           "math_kept": km_n, "math_n": int((Bn[(n, "math")] >= 0).sum()),
                           "bins_fresh": np.bincount(Bn[(n, "fresh")][Bn[(n, "fresh")] >= 0], minlength=NB).tolist(),
                           "bins_math": np.bincount(Bn[(n, "math")][Bn[(n, "math")] >= 0], minlength=NB).tolist(),
                           "orig_fresh_over_math": float(np.exp(rows[-1][2])), "excess_modal_fresh_over_math": float(np.exp(rows[-1][5])),
                           "unmatched": dict(zip(("orig_fresh_over_math", "excess_modal_fresh_over_math"), np.exp(
                               np.subtract(eff(A[(n, "fresh")].sum(0)), eff(A[(n, "math")].sum(0)))).tolist()))}
        return np.mean(rows, axis=0)

    nf, nm = len(ids["fresh"]), len(ids["math"])
    per_pair = {}
    est = stat(np.arange(nf), np.arange(nm), per_pair)
    rng = np.random.default_rng(5)
    bs = np.array([stat(rng.integers(0, nf, nf), rng.integers(0, nm, nm)) for _ in range(n_boot)])
    labs = ("orig_math", "orig_fresh", "orig_fresh_over_math", "excess_modal_math", "excess_modal_fresh", "excess_modal_fresh_over_math")
    res = {lab: {"est": float(np.exp(est[j])), "ci": np.exp(np.quantile(bs[:, j], [.025, .975])).tolist()} for j, lab in enumerate(labs)}
    res["pairs"] = per_pair
    for k in labs:
        print(f"{k:30s} x{res[k]['est']:.2f} [{res[k]['ci'][0]:.2f},{res[k]['ci'][1]:.2f}]")
    for n, v in per_pair.items():
        print(f"  {n:28s} fresh kept {v['fresh_kept']}/{v['fresh_n']}  math kept {v['math_kept']}/{v['math_n']}  "
              f"bins F {v['bins_fresh']} M {v['bins_math']}  orig f/m x{v['orig_fresh_over_math']:.2f}  excess f/m x{v['excess_modal_fresh_over_math']:.2f}")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
