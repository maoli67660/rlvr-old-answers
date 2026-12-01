"""Two checks on the estimators of bench/selection.py and bench/fresh_controls.py asked for by mock review 3.

1. Null calibration (base vs base). Each base model's 16 samples per problem are split at random into a
   selection third (6 samples, plays the role of base samples 1-8), a "base" third (5) and a "RL" third (5).
   Both "models" are the same, so every true ratio and excess is 1. We rerun the exact estimators of
   selection.py (original-answer ratio, excess vs sibling, excess vs held-out modal, frequency-matched excess)
   over several random splits and report the mean estimate (bias) and how often the 95% bootstrap CI covers 1.

2. Joint cross-pair bootstrap. Pairs share problems, and some share base models (hence the very same base
   samples), so their estimates are correlated and HKSJ pooling treats them as independent. Here one bootstrap
   draw resamples original problems once for all pairs; the pooled effect is the equal-weight mean of the pairs'
   log effects. Done for the six public MATH-Perturb pairs and for fresh vs MATH-P-Simple (fresh problems and
   MATH problems resampled independently, each jointly across pairs).

    uv run python bench/robust_stats.py [null|joint|all]   -> results/robust_stats.json
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as S  # noqa: E402
import fresh_controls as FC  # noqa: E402
from fresh import PAIRS as FRESH_PAIRS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "robust_stats.json"
BASES = {"Qwen2.5-Math-7B (SimpleRL template)": "s1_qmath_base", "Qwen2.5-7B (SimpleRL template)": "s1_qwen7b_base",
         "Llama-3.1-8B": "s1_llama8b_base_all", "DeepSeek-Math-7B": "s2_ds_base_all",
         "Qwen2.5-Math-7B (Oat template)": "s3_oat_base", "Qwen2.5-7B (ORZ template)": "s3_orz_base", "Qwen2.5-1.5B": "t1_base"}
PUBLIC = [p for p in S.PAIRS if p[0] in ("SimpleRL Qwen2.5-Math-7B", "SimpleRL Qwen2.5-7B", "SimpleRL Llama-3.1-8B",
                                          "SimpleRL DeepSeek-Math-7B", "Oat-Zero Qwen2.5-Math-7B", "ORZ Qwen2.5-7B")]


N_SPLIT = 50


def split_rng(j: int):
    """generator of null split j; the same 50 splits serve every null calibration (here and in freq_regression.py)"""
    return np.random.default_rng([2026, j])


def split(B: dict, rng) -> tuple:
    """pseudo (base, RL) sample dicts from one model: selection samples get indices < 8, scored ones >= 8"""
    pb, pr = {}, {}
    for k, rows in B.items():
        rows = [rows[j] for j in rng.permutation(len(rows))]
        sel, b, r = rows[:6], rows[6:11], rows[11:16]
        pb[k] = [(n, p, c) for n, (_, p, c) in enumerate(sel)] + [(8 + n, p, c) for n, (_, p, c) in enumerate(b)]
        pr[k] = [(8 + n, p, c) for n, (_, p, c) in enumerate(r)]
    return pb, pr


def null_one(name, stem, n_split=N_SPLIT, n_boot=400):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    rng = np.random.default_rng([1, list(BASES).index(name)])  # bootstrap draws; splits come from split_rng
    B = S.load(stem)
    est = {k: [] for k in ("orig", "excess_sibling", "excess_modal", "excess_fmatch")}
    cover = {k: [] for k in est}
    for j in range(n_split):
        pb, pr = split(B, split_rng(j))
        tg = S.targets(probs, pb)
        o = S.ratio_stats(S.counts(pb, tg, "orig", False), S.counts(pr, tg, "orig", False), rng, n_boot)
        sib = S.ratio_stats(S.counts(pb, tg, "sibling", False), S.counts(pr, tg, "sibling", False), rng, n_boot)
        oh = S.ratio_stats(S.counts(pb, tg, "orig", True), S.counts(pr, tg, "orig", True), rng, n_boot)
        mod = S.ratio_stats(S.counts(pb, tg, "modal", True), S.counts(pr, tg, "modal", True), rng, n_boot)
        est["orig"].append(np.log(o["unc"])); cover["orig"].append(o["unc_ci"][0] <= 1 <= o["unc_ci"][1])
        for lab, (e, ci) in (("excess_sibling", S.excess(o, sib, rng, n_boot)), ("excess_modal", S.excess(oh, mod, rng, n_boot))):
            est[lab].append(e); cover[lab].append(ci[0] <= 0 <= ci[1])
        fm = S.fmatch(pb, pr, tg, rng, n_boot // 2)
        if fm is not None and np.isfinite(fm[0]):
            est["excess_fmatch"].append(fm[0]); cover["excess_fmatch"].append(fm[1][0] <= 0 <= fm[1][1])
    res = {k: {"mean_ratio": float(np.exp(np.mean(v))), "sd_log": float(np.std(v)), "coverage": float(np.mean(cover[k])),
               "n": len(v)} for k, v in est.items() if v}
    print(name, {k: f"x{v['mean_ratio']:.2f} sd {v['sd_log']:.2f} cov {v['coverage']:.2f}" for k, v in res.items()}, flush=True)
    return res


def null(n_split=N_SPLIT, n_boot=400):
    with ProcessPoolExecutor(len(BASES)) as ex:
        futs = {name: ex.submit(null_one, name, stem, n_split, n_boot) for name, stem in BASES.items()}
        return {name: f.result() for name, f in futs.items()}


def cluster_arrays(name, bstem, rstem, probs, clusters):
    """per original problem (cluster), summed counts [n, err, hits] for base and RL, for the four quantities.
    As in selection.excess, each excess compares the old answer with its control on the items where both are
    defined: orig_s/sibling on the items with a sibling answer, orig_h/modal on those with a held-out modal answer."""
    B, R = S.load(bstem), S.load(rstem)
    tg = S.targets(probs, B)
    C = {lab: (S.counts(B, tg, which, half), S.counts(R, tg, which, half)) for lab, which, half in
         (("orig", "orig", False), ("sibling", "sibling", False), ("orig_h", "orig", True), ("modal", "modal", True))}
    keys = {lab: set(cb) & set(cr) for lab, (cb, cr) in C.items()}
    keys["orig_s"] = keys["sibling"] = keys["orig"] & keys["sibling"]
    keys["orig_h"] = keys["modal"] = keys["orig_h"] & keys["modal"]
    C["orig_s"] = C["orig"]
    out = {}
    for lab, (cb, cr) in C.items():
        a = np.zeros((len(clusters), 2, 3))
        for k in keys[lab]:
            c = clusters[k[1].split("-", 1)[1]]
            a[c, 0] += cb[k]; a[c, 1] += cr[k]
        out[lab] = a
    return out


def lr(a, k):
    s = a[k].sum(0)
    return np.log(max(s[1, 2], .5) / max(s[1, 0], 1)) - np.log(max(s[0, 2], .5) / max(s[0, 0], 1))


def joint_public(n_boot=4000, pairs=PUBLIC):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    clusters = {n: j for j, n in enumerate(nums)}
    A = {name: cluster_arrays(name, b, r, probs, clusters) for name, b, r in pairs}
    stat = lambda k: [np.mean([f(A[n], k) for n in A]) for f in (
        lambda a, k: lr(a["orig"], k),
        lambda a, k: lr(a["orig_s"], k) - lr(a["sibling"], k),
        lambda a, k: lr(a["orig_h"], k) - lr(a["modal"], k))]
    rng = np.random.default_rng(2)
    allk = np.arange(len(nums))
    est = stat(allk)
    bs = np.array([stat(rng.integers(0, len(nums), len(nums))) for _ in range(n_boot)])
    res = {lab: {"est": float(np.exp(est[j])), "ci": np.exp(np.quantile(bs[:, j], [.025, .975])).tolist(),
                 "ci_bonf3": np.exp(np.quantile(bs[:, j], [.025 / 3, 1 - .025 / 3])).tolist()}  # 3 primary excesses
           for j, lab in enumerate(("orig", "excess_sibling", "excess_modal"))}
    print(f"joint public (equal-weight mean of {len(pairs)} pairs):", {k: f"x{v['est']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]" for k, v in res.items()})
    return res


def joint_fresh(n_boot=4000):
    probs = {}
    for fn in ("eval_sets.jsonl", "eval_sets_fresh.jsonl"):
        probs.update({p["id"]: p for p in map(json.loads, (ROOT / "data" / fn).open())})
    orig = {i: str(p["orig_answer"]) for i, p in probs.items() if p.get("orig_answer") and p["set"] in ("fresh_pert", "math_p_simple")}
    pairs = [p for p in FRESH_PAIRS if "R1" not in p[0] and "public" not in p[0]
             and (ROOT / "results" / "samples" / f"{p[2]}.jsonl").exists()]
    # old-answer share on all 16 samples, as in the per-pair rows (fresh.py); the excess on samples 9-16 (fresh_controls)
    hits = lambda i, rows: [len(rows), sum((not r["correct_srl"]) and r.get("pred_srl") is not None and FC.eq(r["pred_srl"], orig[i]) for r in rows)]
    data = {}
    for name, fb, fr, mb, mr in pairs:
        for lab, b, r, st in (("fresh", fb, fr, "fresh_pert"), ("math", mb, mr, "math_p_simple")):
            Bs, Rs = FC.load(b, st), FC.load(r, st)
            P = FC.per_problem(Bs, Rs, orig)
            data[(name, lab)] = {i: (*v, hits(i, Bs[i]) + hits(i, Rs[i])) for i, v in P.items()}
    ids = {lab: sorted(set.union(*[set(data[(n, lab)]) for n, *_ in pairs])) for lab in ("fresh", "math")}
    arr = {}
    for (name, lab), P in data.items():
        a = np.zeros((len(ids[lab]), 10))
        for j, i in enumerate(ids[lab]):
            if i in P:
                a[j] = P[i][1] + P[i][2] + P[i][3]  # bn bo bm rn ro rm (samples 9-16), bN bO rN rO (all samples)
        arr[(name, lab)] = a

    def eff(a, k):
        s = a[k].sum(0)
        lo = np.log(max(s[4], .5) / s[3]) - np.log(max(s[1], .5) / s[0])
        lm = np.log(max(s[5], .5) / s[3]) - np.log(max(s[2], .5) / s[0])
        la = np.log(max(s[9], .5) / s[8]) - np.log(max(s[7], .5) / s[6])
        return la, lo - lm

    def stat(kf, km):
        f = np.array([eff(arr[(n, "fresh")], kf) for n, *_ in pairs]).mean(0)
        m = np.array([eff(arr[(n, "math")], km) for n, *_ in pairs]).mean(0)
        return [m[0], f[0], f[0] - m[0], m[1], f[1], f[1] - m[1]]
    rng = np.random.default_rng(3)
    nf, nm = len(ids["fresh"]), len(ids["math"])
    est = stat(np.arange(nf), np.arange(nm))
    bs = np.array([stat(rng.integers(0, nf, nf), rng.integers(0, nm, nm)) for _ in range(n_boot)])
    labs = ("orig_math", "orig_fresh", "orig_fresh_over_math", "excess_modal_math", "excess_modal_fresh", "excess_modal_fresh_over_math")
    res = {lab: {"est": float(np.exp(est[j])), "ci": np.exp(np.quantile(bs[:, j], [.025, .975])).tolist()} for j, lab in enumerate(labs)}
    res["pairs"] = [n for n, *_ in pairs]
    print("joint fresh:", {k: f"x{v['est']:.2f} [{v['ci'][0]:.2f},{v['ci'][1]:.2f}]" for k, v in res.items() if k != "pairs"})
    return res


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    if what in ("joint", "all"):
        out["joint_public"] = joint_public()
        out["joint_fresh"] = joint_fresh()
    if what in ("null", "all"):
        out["null"] = null()
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
