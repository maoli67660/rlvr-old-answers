"""Does the original answer survive RLVR better than wrong answers the base model gives equally often?

Answers review objection 2 (generic error redistribution): GRPO penalises a wrong answer in proportion to how
often it is sampled, so frequent errors (e.g. the modal control) may fall faster for reasons unrelated to
familiarity. Here every candidate wrong answer of every perturbed item is one row:
  candidates  - the original answer, the sibling answer, and every distinct wrong answer the base model gives in
                samples 1-8 (selection half);
  covariate   - c1, the candidate's count among base samples 1-8, as strata 0, 1, 2, 3, 4+;
  outcome     - y_b, y_r: the candidate's count among samples 9-16 of the base and the RL model.
Conditional on y_b + y_r, y_r ~ Binomial(y_b + y_r, p) with logit p = log(n_r / n_b) + x'beta: a conditional
Poisson model whose coefficients are log RLVR/base rate ratios, so the per-answer base rate drops out.
  x = stratum dummies + is_orig + is_sib                       (model "strata")
  x = item fixed effects + stratum dummies + is_orig + is_sib  (model "fe": compares answers within a problem,
                                                               absorbing problem-level sharpening)
beta_orig is the familiarity excess over frequency-matched other wrong answers; beta_orig - beta_sib the excess
over the sibling answer at equal base frequency. Cluster bootstrap by original problem; the six public pairs are
pooled by an equal-weight mean of their coefficients under one joint problem resample. Calibrated on the
base-vs-base null of robust_stats.py and on the random-reward run R2.

    uv run python bench/freq_regression.py [pairs|null|contrasts|all|fresh]   -> results/freq_regression.json
"""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as S  # noqa: E402
from grader import alternatives  # noqa: E402
from robust_stats import BASES, N_SPLIT, PUBLIC, split, split_rng  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / ("freq_regression.json" if S.EXTRACT == "srl" else f"freq_regression_{S.EXTRACT}.json")
NAMES = ["s1", "s2", "s3", "s4", "orig", "sib"]  # stratum 0 is the reference


def rows_for(B: dict, R: dict, tg: dict, probs: dict) -> list:
    """(item, c1, is_orig, is_sib, y_b, n_b, y_r, n_r) per candidate answer"""
    out = []
    for k, t in tg.items():
        b1 = [pr for smp, pr, c in B.get(k, []) if smp < 8 and pr and not c]
        b2 = [(pr, c) for smp, pr, c in B.get(k, []) if smp >= 8]
        r2 = [(pr, c) for smp, pr, c in R.get(k, []) if smp >= 8]
        if not b2 or not r2:
            continue
        new_alts = alternatives(str(probs[k]["answer"])) or [str(probs[k]["answer"])]
        cands = [[t["orig"], 0, True, False]]  # rep, c1, is_orig, is_sib
        if t["sibling"] is not None:
            cands.append([t["sibling"], 0, False, True])
        for pr in b1:
            hit = next((c for c in cands if S.key(pr) == S.key(c[0]) or S.eq(pr, c[0])), None)
            if hit is None:
                if any(S.eq(pr, a) for a in new_alts):
                    continue
                hit = [pr, 0, False, False]
                cands.append(hit)
            hit[1] += 1
        yb, yr = [0] * len(cands), [0] * len(cands)
        for scored, y in ((b2, yb), (r2, yr)):
            for pr, c in scored:
                if c or not pr:
                    continue
                j = next((j for j, cd in enumerate(cands) if S.key(pr) == S.key(cd[0]) or S.eq(pr, cd[0])), None)
                if j is not None:
                    y[j] += 1
        for j, (_, c1, io, isb) in enumerate(cands):
            out.append((k, c1, io, isb, yb[j], len(b2), yr[j], len(r2)))
    return out


def design(rows: list):
    """informative rows only (y_b + y_r > 0)"""
    rows = [r for r in rows if r[4] + r[6] > 0]
    items = sorted({r[0] for r in rows})
    ix = {k: n for n, k in enumerate(items)}
    st = np.array([min(r[1], 4) for r in rows])
    X = np.column_stack([st == s for s in (1, 2, 3, 4)] + [[r[2] for r in rows], [r[3] for r in rows]]).astype(float)
    return {"items": items, "item": np.array([ix[r[0]] for r in rows]), "X": X,
            "T": np.array([r[4] + r[6] for r in rows], float), "y": np.array([r[6] for r in rows], float),
            "off": np.log(np.array([r[7] / r[5] for r in rows]))}


def fit(X, y, T, off, item=None, n_item=0, w=None, ridge=1e-2, iters=60):
    """weighted binomial logit by Newton; with item, item intercepts by blockwise Newton (ridge keeps all-or-none
    items finite). w are bootstrap multiplicities."""
    w = np.ones(len(y)) if w is None else w
    Xi = np.column_stack([np.ones(len(y)), X]) if item is None else X
    beta, a = np.zeros(Xi.shape[1]), np.zeros(n_item)
    for _ in range(iters):
        eta = off + Xi @ beta + (a[item] if item is not None else 0)
        p = 1 / (1 + np.exp(-eta))
        if item is not None:
            g = np.bincount(item, w * (y - T * p), n_item) - ridge * a
            h = np.bincount(item, w * T * p * (1 - p), n_item) + ridge
            a += g / h
            eta = off + Xi @ beta + a[item]
            p = 1 / (1 + np.exp(-eta))
        W = w * T * p * (1 - p)
        H = Xi.T @ (Xi * W[:, None]) + ridge * np.eye(Xi.shape[1])
        step = np.linalg.solve(H, Xi.T @ (w * (y - T * p)) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta if item is None else np.concatenate([[np.nan], beta])  # index 0 = intercept


def coefs(d, w=None, fe=False):
    """(beta_orig, beta_orig - beta_sib); item-level bootstrap multiplicities w_item -> row weights"""
    rw = None if w is None else w[d["item"]]
    if fe:
        keep = rw > 0 if rw is not None else slice(None)
        it = d["item"][keep]
        b = fit(d["X"][keep], d["y"][keep], d["T"][keep], d["off"][keep], it, len(d["items"]),
                None if rw is None else rw[keep])
    else:
        b = fit(d["X"], d["y"], d["T"], d["off"], w=rw)
    o, s = b[1 + NAMES.index("orig")], b[1 + NAMES.index("sib")]
    return o, o - s


def item_weights(items, nums_draw):
    """bootstrap multiplicity of each item from a draw of original-problem numbers (P-Simple/P-Hard share one)"""
    cnt = defaultdict(int)
    for n in nums_draw:
        cnt[n] += 1
    return np.array([cnt[k[1].split("-", 1)[1]] for k in items], float)


def pair_design(probs, bstem, rstem, cache):
    B = cache.setdefault(bstem, S.load(bstem)); R = cache.setdefault(rstem, S.load(rstem))
    return design(rows_for(B, R, S.targets(probs, B), probs))


def pairs(n_boot=1000):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    rng = np.random.default_rng(0)
    draws = [rng.choice(nums, len(nums)) for _ in range(n_boot)]  # shared by all pairs (joint bootstrap)
    cache, res, boots = {}, {}, {}
    for name, bstem, rstem in S.PAIRS:
        try:
            d = pair_design(probs, bstem, rstem, cache)
        except FileNotFoundError:
            continue
        r = {"rows": len(d["y"]), "orig_rows": int(d["X"][:, 4].sum()), "sib_rows": int(d["X"][:, 5].sum())}
        for fe in (False, True):
            lab = "fe" if fe else "strata"
            est = coefs(d, fe=fe)
            bs = np.array([coefs(d, item_weights(d["items"], dr), fe) for dr in draws])
            boots[(name, lab)] = bs
            r[lab] = {"orig": [float(np.exp(est[0])), np.exp(np.nanquantile(bs[:, 0], [.025, .975])).tolist()],
                      "orig_vs_sib": [float(np.exp(est[1])), np.exp(np.nanquantile(bs[:, 1], [.025, .975])).tolist()],
                      "est_log": [float(est[0]), float(est[1])]}
        res[name] = r
        f = lambda v: f"x{v[0]:.2f} [{v[1][0]:.2f},{v[1][1]:.2f}]"
        print(f"{name:32s} rows {r['rows']:5d} (orig {r['orig_rows']:3d}, sib {r['sib_rows']:3d}) | strata: orig {f(r['strata']['orig'])}"
              f"  vs sib {f(r['strata']['orig_vs_sib'])} | FE: orig {f(r['fe']['orig'])}  vs sib {f(r['fe']['orig_vs_sib'])}", flush=True)
    pooled = {}
    for lab in ("strata", "fe"):
        pub = [p[0] for p in PUBLIC if p[0] in res]
        est = np.mean([res[p][lab]["est_log"] for p in pub], axis=0)
        bs = np.nanmean([boots[(p, lab)] for p in pub], axis=0)
        pooled[lab] = {"orig": [float(np.exp(est[0])), np.exp(np.nanquantile(bs[:, 0], [.025, .975])).tolist()],
                       "orig_vs_sib": [float(np.exp(est[1])), np.exp(np.nanquantile(bs[:, 1], [.025, .975])).tolist()],
                       "orig_bonf3": np.exp(np.nanquantile(bs[:, 0], [.025 / 3, 1 - .025 / 3])).tolist(),  # 3 primary excesses
                       "pairs": pub}
        print(f"POOLED six public ({lab}): orig x{pooled[lab]['orig'][0]:.2f} {np.round(pooled[lab]['orig'][1], 2).tolist()}"
              f"  vs sib x{pooled[lab]['orig_vs_sib'][0]:.2f} {np.round(pooled[lab]['orig_vs_sib'][1], 2).tolist()}", flush=True)
    return {"pairs": res, "pooled_public": pooled}


def null_one(name, stem, n_split=N_SPLIT, n_boot=200):
    """base-vs-base: every true coefficient is 0 (ratio 1); the splits of robust_stats.null"""
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    rng = np.random.default_rng([1, list(BASES).index(name)])  # bootstrap draws
    B = S.load(stem)
    est = defaultdict(list); cover = defaultdict(list)
    for j in range(n_split):
        pb, pr = split(B, split_rng(j))
        d = design(rows_for(pb, pr, S.targets(probs, pb), probs))
        for fe in (False, True):
            lab = "fe" if fe else "strata"
            e = coefs(d, fe=fe)
            bs = np.array([coefs(d, item_weights(d["items"], rng.choice(nums, len(nums))), fe) for _ in range(n_boot)])
            for jj, q in enumerate(("orig", "orig_vs_sib")):
                ci = np.nanquantile(bs[:, jj], [.025, .975])
                est[f"{lab}_{q}"].append(e[jj]); cover[f"{lab}_{q}"].append(ci[0] <= 0 <= ci[1])
    res = {k: {"mean_ratio": float(np.exp(np.mean(v))), "sd_log": float(np.std(v)),
               "coverage": float(np.mean(cover[k])), "n": len(v)} for k, v in est.items()}
    print(name, {k: f"x{v['mean_ratio']:.2f} sd {v['sd_log']:.2f} cov {v['coverage']:.2f}" for k, v in res.items()}, flush=True)
    return res


def null(n_split=N_SPLIT, n_boot=200):
    with ProcessPoolExecutor(len(BASES)) as ex:
        futs = {name: ex.submit(null_one, name, stem, n_split, n_boot) for name, stem in BASES.items()}
        return {name: f.result() for name, f in futs.items()}


STEP60 = [("R0 s1", "st_r0_s1_step60"), ("R0 s2", "st_r0_s2_step60"), ("R1 s1", "st_r1_s1_step60"),
          ("R1 s2", "st_r1_s2_step60"), ("R3", "st_r3_s1_step60"), ("R2", "st_r2_s1_step60")]
RECIPE = {"SimpleRL Qwen2.5-Math-7B": "SimpleRL", "SimpleRL Qwen2.5-7B": "SimpleRL", "SimpleRL Llama-3.1-8B": "SimpleRL",
          "SimpleRL DeepSeek-Math-7B": "SimpleRL", "Oat-Zero Qwen2.5-Math-7B": "Oat-Zero", "ORZ Qwen2.5-7B": "ORZ"}


def contrasts(n_boot=1000):
    """(a) step-60 retrained runs against the random-reward run R2, all from one base, paired by one problem resample;
    (b) leave-one-recipe-out pooling of the six public pairs under the joint bootstrap. strata model only."""
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    rng = np.random.default_rng(2)
    draws = [rng.choice(nums, len(nums)) for _ in range(n_boot)]
    cache, est, bs = {}, {}, {}
    runs = [(lab, "t1_base", stem) for lab, stem in STEP60] + [p for p in PUBLIC]
    for name, bstem, rstem in runs:
        d = pair_design(probs, bstem, rstem, cache)
        est[name] = np.array(coefs(d))
        bs[name] = np.array([coefs(d, item_weights(d["items"], dr)) for dr in draws])
        print(f"{name:28s} orig x{np.exp(est[name][0]):.2f}  vs sib x{np.exp(est[name][1]):.2f}", flush=True)
    q = lambda e, b: [float(np.exp(e)), np.exp(np.nanquantile(b, [.025, .975])).tolist()]
    out = {"vs_R2": {}, "loro": {}}
    groups = {lab: [lab] for lab, _ in STEP60 if lab != "R2"}
    groups["R0+R1 mean"] = ["R0 s1", "R0 s2", "R1 s1", "R1 s2"]
    for g, members in groups.items():
        e = np.mean([est[m] for m in members], axis=0) - est["R2"]
        b = np.nanmean([bs[m] for m in members], axis=0) - bs["R2"]
        out["vs_R2"][g] = {"orig": q(e[0], b[:, 0]), "orig_vs_sib": q(e[1], b[:, 1])}
    pub = [p[0] for p in PUBLIC]
    for drop in [None, "SimpleRL", "Oat-Zero", "ORZ"]:
        members = [p for p in pub if RECIPE[p] != drop]
        e = np.mean([est[m] for m in members], axis=0)
        b = np.nanmean([bs[m] for m in members], axis=0)
        out["loro"][f"without {drop}" if drop else "all six"] = {"pairs": members, "orig": q(e[0], b[:, 0]),
                                                                "orig_vs_sib": q(e[1], b[:, 1])}
    f = lambda v: f"x{v[0]:.2f} [{v[1][0]:.2f},{v[1][1]:.2f}]"
    for sec, r in out.items():
        for g, v in r.items():
            print(f"{sec:6s} {g:16s} orig {f(v['orig'])}   vs sib {f(v['orig_vs_sib'])}", flush=True)
    return out


def load_set(stem: str, st: str) -> dict:
    """(set, id) -> list of (sample, pred, correct) for one problem set, SimpleRL grading"""
    d = defaultdict(list)
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] == st:
            d[(st, r["id"])].append((r["sample"], r.get("pred_srl"), bool(r["correct_srl"])))
    return d


def fresh(n_boot=1000, n_split=N_SPLIT, n_boot_null=200):
    """Fresh problems vs MATH-P-Simple for the checkpoints of bench/fresh.py. Fresh problems have no sibling, so the
    sibling candidate is dropped on MATH-P-Simple too and only beta_orig (strata model) is compared. The seven pairs
    of tab:fresh are pooled by an equal-weight mean under one joint resample (fresh and MATH problems drawn
    independently, each shared by all pairs). Null: base-vs-base splits on the fresh perturbations."""
    from fresh import PAIRS as FRESH_PAIRS
    probs = {}
    for fn in ("eval_sets.jsonl", "eval_sets_fresh.jsonl"):
        probs.update({(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / fn).open())})
    sets = {"fresh": "fresh_pert", "math": "math_p_simple"}
    tg = {lab: {k: {"orig": str(p["orig_answer"]), "sibling": None} for k, p in probs.items()
                if k[0] == st and p.get("orig_answer")} for lab, st in sets.items()}
    nums = {lab: sorted({k[1].split("-", 1)[1] for k in tg[lab]}) for lab in sets}
    rng = np.random.default_rng(3)
    draws = {lab: [rng.choice(nums[lab], len(nums[lab])) for _ in range(n_boot)] for lab in sets}
    cache, est, bs, res = {}, {}, {}, {}
    for name, fb, fr, mb, mr in FRESH_PAIRS:
        for lab, b, r in (("fresh", fb, fr), ("math", mb, mr)):
            B = cache.setdefault((b, lab), load_set(b, sets[lab])); R = cache.setdefault((r, lab), load_set(r, sets[lab]))
            d = design(rows_for(B, R, tg[lab], probs))
            est[(name, lab)] = coefs(d)[0]
            bs[(name, lab)] = np.array([coefs(d, item_weights(d["items"], dr))[0] for dr in draws[lab]])
        q = lambda e, b: [float(np.exp(e)), np.exp(np.nanquantile(b, [.025, .975])).tolist()]
        res[name] = {lab: q(est[(name, lab)], bs[(name, lab)]) for lab in sets}
        print(f"{name:34s} fresh x{res[name]['fresh'][0]:.2f} {np.round(res[name]['fresh'][1], 2).tolist()}"
              f"  MATH-P-Simple x{res[name]['math'][0]:.2f} {np.round(res[name]['math'][1], 2).tolist()}", flush=True)
    pooled_pairs = [p[0] for p in FRESH_PAIRS if "R1" not in p[0] and "public" not in p[0]]
    e = {lab: np.mean([est[(p, lab)] for p in pooled_pairs]) for lab in sets}
    b = {lab: np.nanmean([bs[(p, lab)] for p in pooled_pairs], axis=0) for lab in sets}
    q = lambda e, b: [float(np.exp(e)), np.exp(np.nanquantile(b, [.025, .975])).tolist()]
    pooled = {"pairs": pooled_pairs, "fresh": q(e["fresh"], b["fresh"]), "math": q(e["math"], b["math"]),
              "fresh_over_math": q(e["fresh"] - e["math"], b["fresh"] - b["math"])}
    print("POOLED", {k: v for k, v in pooled.items() if k != "pairs"}, flush=True)
    null_res = {}
    rng = np.random.default_rng(4)
    for name, fb, *_ in FRESH_PAIRS:
        if fb in null_res:
            continue
        B = cache[(fb, "fresh")]
        ests, cover = [], []
        for j in range(n_split):
            pb, pr = split(B, split_rng(j))
            d = design(rows_for(pb, pr, tg["fresh"], probs))
            e0 = coefs(d)[0]
            bb = np.array([coefs(d, item_weights(d["items"], rng.choice(nums["fresh"], len(nums["fresh"]))))[0]
                           for _ in range(n_boot_null)])
            ci = np.nanquantile(bb, [.025, .975])
            ests.append(e0); cover.append(ci[0] <= 0 <= ci[1])
        null_res[fb] = {"mean_ratio": float(np.exp(np.mean(ests))), "sd_log": float(np.std(ests)),
                        "coverage": float(np.mean(cover)), "n": n_split}
        print(f"null {fb:16s} x{null_res[fb]['mean_ratio']:.2f} cov {null_res[fb]['coverage']:.2f}", flush=True)
    return {"pairs": res, "pooled": pooled, "null": null_res}


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "fresh":
        out = json.loads(OUT.read_text()) if OUT.exists() else {}
        out["fresh"] = fresh()
        OUT.write_text(json.dumps(out, indent=1, default=float))
        return
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    if what in ("pairs", "all"):
        out.update(pairs())
    if what in ("null", "all"):
        out["null"] = null()
    if what in ("contrasts", "all"):
        out["contrasts"] = contrasts()
    OUT.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
