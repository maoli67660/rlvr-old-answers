"""Is the original-answer effect familiarity, or accuracy-driven selection / generic sharpening?

Answers the mock review's two main objections with the existing samples (SimpleRL grading):
  1. Unconditional rate: original-answer responses / ALL responses (not / errors), RL vs base.
  2. Plausibility-matched controls, each scored exactly like the original answer:
       sibling - the answer of the other perturbation of the same original (P-Hard for P-Simple and vice
                 versa): plausible for the problem, but written in 2025 and so unfamiliar to every model;
       modal   - the base model's most frequent wrong answer other than the original/new answer, chosen on
                 base samples 0-7 and evaluated on samples 8-15 of both models (avoids regression to the mean);
       shuffled- another problem's original answer (chance).
     For each control: RL/base ratio, and the familiarity excess log(ratio_orig) - log(ratio_control) with a
     paired problem bootstrap. A positive excess means the original answer is amplified beyond what generic
     concentration on plausible answers explains.
  3. Ratio vs accuracy across the 1.5B checkpoints (printed for plotting).

    uv run python bench/selection.py
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import os

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grader import alternatives, equivalent, equivalent_gold, extract_lenient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETS = ("math_p_simple", "math_p_hard")
PAIRS = [("SimpleRL Qwen2.5-Math-7B", "s1_qmath_base", "s1_qmath_rl"),
         ("SimpleRL Qwen2.5-7B", "s1_qwen7b_base", "s1_qwen7b_rl"),
         ("SimpleRL Llama-3.1-8B", "s1_llama8b_base_all", "s1_llama8b_rl_all"),
         ("SimpleRL DeepSeek-Math-7B", "s2_ds_base_all", "s2_ds_rl_all"),
         ("Oat-Zero Qwen2.5-Math-7B", "s3_oat_base", "s3_oat_rl"),
         ("ORZ Qwen2.5-7B", "s3_orz_base", "s3_orz_rl"),
         ("SimpleRL Qwen2.5-14B", "sc_q14_base", "sc_q14_rl"),
         ("SimpleRL Mistral-Small-24B", "sc_m24L_base", "sc_m24L_rl"),  # 8,192-token rerun (3,072 truncated 79% of RL)
         ("SimpleRL Qwen2.5-32B", "sc_q32_base", "sc_q32_rl"),
         ("SimpleRL Qwen2.5-1.5B (public)", "t1_base", "t1_public_rl"),
         ("Self-trained R0 s1 step100", "t1_base", "st_r0_s1_step100"),
         ("Self-trained R0 s2 step60", "t1_base", "st_r0_s2_step60"),
         ("Self-trained R1 s1 step100", "t1_base", "st_r1_s1_step100"),
         ("Self-trained R1 s2 step60", "t1_base", "st_r1_s2_step60"),
         ("Self-trained R2 step60", "t1_base", "st_r2_s1_step60")]


@lru_cache(maxsize=None)
def eq(pred: str, target: str) -> bool:
    return equivalent(pred, target)


def key(a: str) -> str:
    return re.sub(r"\s|\\!|\$|\\left|\\right", "", str(a))


EXTRACT = os.environ.get("EXTRACT", "srl")  # "srl": SimpleRL protocol; "strict": boxed, else "answer is", no last-number fallback;
# "lastnum": last number of every response (same reading for base and RL); "lenient": grader.extract_lenient
FINISHED = os.environ.get("FINISHED") == "1"  # drop responses that hit the token limit


def lastnum(resp: str) -> str | None:
    """SimpleRL's last-number fallback applied to every response, boxed or not: the same reading for base and RL"""
    nums = re.findall(r"-?\d*\.?\d+", resp.replace(",", ""))
    return nums[-1] if nums else None


REEXTRACT = {"lastnum": lastnum, "lenient": extract_lenient}  # re-read responses (extraction sensitivity)


def load(stem: str) -> dict:
    """(set, id) -> list of (sample, pred, correct)"""
    d = defaultdict(list)
    pk, ck = ("pred_srl", "correct_srl") if EXTRACT == "srl" else ("pred", "correct")
    gold = {(p["set"], p["id"]): str(p["answer"]) for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())} \
        if EXTRACT in REEXTRACT else None
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] in SETS and not (FINISHED and r.get("truncated")):
            if gold is None:
                d[(r["set"], r["id"])].append((r["sample"], r.get(pk), bool(r[ck])))
            else:
                pr = REEXTRACT[EXTRACT](r["response"])
                d[(r["set"], r["id"])].append((r["sample"], pr, equivalent_gold(pr, gold[(r["set"], r["id"])])))
    return d


def concentration(st: dict) -> dict:
    """problems contributing >= 1 hit (base, RL) and the unconditional ratio without the 10 problems with most hits"""
    b, r, ids = st["b"], st["r"], st["ids"]
    top = np.argsort(-(b[:, 2] + r[:, 2]))[:10]
    keep = np.setdiff1d(np.arange(len(ids)), top)
    unc = lambda x: x[:, 2].sum() / x[:, 0].sum()
    return {"problems_with_hits": [int((b[:, 2] > 0).sum()), int((r[:, 2] > 0).sum())],
            "unc_without_top10": float(unc(r[keep]) / max(unc(b[keep]), 1e-9))}


def targets(probs: dict, base: dict) -> dict:
    """(set, id) -> {"orig","sibling","modal","shuffled": target or None}"""
    items = [k for k, p in probs.items() if p["set"] in SETS and p.get("orig_answer")]
    rng = random.Random(0)
    out = {}
    for s, i in items:
        p = probs[(s, i)]
        new_alts = alternatives(str(p["answer"])) or [str(p["answer"])]
        orig = str(p["orig_answer"])
        num = i.split("-", 1)[1]
        sib_id = ("phard-" if s == "math_p_simple" else "psimple-") + num
        sib = probs.get(("math_p_hard" if s == "math_p_simple" else "math_p_simple", sib_id), {}).get("answer")
        if sib is not None and (len(alternatives(str(sib))) > 1 or eq(str(sib), orig)
                                or any(eq(str(sib), a) for a in new_alts)):
            sib = None
        wrong = [pr for smp, pr, c in base.get((s, i), []) if smp < 8 and pr and not c and not eq(pr, orig)]
        cnt = Counter(key(pr) for pr in wrong)
        mk = next((k for k, n in cnt.most_common() if n >= 2), None)
        modal = next(pr for pr in wrong if key(pr) == mk) if mk else None  # representative string, scored by math-verify
        pool = [k for k in items if k[0] == s and k != (s, i)]
        sh = None
        for _ in range(20):
            cand = str(probs[rng.choice(pool)]["orig_answer"])
            if not eq(cand, orig) and not any(eq(cand, a) for a in new_alts):
                sh = cand
                break
        out[(s, i)] = {"orig": orig, "sibling": None if sib is None else str(sib), "modal": modal, "shuffled": sh}
    return out


def counts(samples: dict, tg: dict, which: str, half: bool) -> dict:
    """(set, id) -> [n, errors, hits]; half=True uses samples 8-15 only (for the modal control)."""
    out = {}
    for k, t in tg.items():
        tgt = t[which]
        rows = [x for x in samples.get(k, []) if (x[0] >= 8 if half else True)]
        if tgt is None or not rows:
            continue
        hit = lambda pr: pr is not None and eq(pr, tgt)
        out[k] = [len(rows), sum(not c for _, _, c in rows), sum((not c) and pr is not None and hit(pr) for _, pr, c in rows)]
    return out


def cluster_index(ids: list) -> list:
    """index lists per original problem: P-Simple and P-Hard items of one original share the target answer"""
    g = defaultdict(list)
    for n, k in enumerate(ids):
        g[k[1].split("-", 1)[1]].append(n)
    return list(g.values())


def resample(groups: list, rng) -> np.ndarray:
    pick = rng.integers(0, len(groups), len(groups))
    return np.fromiter((n for c in pick for n in groups[c]), dtype=int)


def ratio_stats(B: dict, R: dict, rng, n_boot=2000):
    ids = sorted(set(B) & set(R))
    groups = cluster_index(ids)
    b, r = np.array([B[i] for i in ids], float), np.array([R[i] for i in ids], float)
    cond = lambda x: x[:, 2].sum() / max(x[:, 1].sum(), 1)
    unc = lambda x: x[:, 2].sum() / x[:, 0].sum()
    bs = []
    for _ in range(n_boot):
        k = resample(groups, rng)
        bs.append((cond(r[k]) / max(cond(b[k]), 1e-9), unc(r[k]) / max(unc(b[k]), 1e-9)))
    bs = np.array(bs)
    return {"ids": ids, "b": b, "r": r, "cond": cond(r) / max(cond(b), 1e-9), "unc": unc(r) / max(unc(b), 1e-9),
            "cond_ci": np.quantile(bs[:, 0], [.025, .975]).tolist(), "unc_ci": np.quantile(bs[:, 1], [.025, .975]).tolist(),
            "hits": (int(b[:, 2].sum()), int(r[:, 2].sum()))}


def excess(o: dict, c: dict, rng, n_boot=2000):
    """familiarity excess on the shared items: log ratio_orig - log ratio_control (conditional and unconditional)"""
    ids = sorted(set(o["ids"]) & set(c["ids"]))
    io, ic = [o["ids"].index(i) for i in ids], [c["ids"].index(i) for i in ids]
    ob, orr, cb, cr = o["b"][io], o["r"][io], c["b"][ic], c["r"][ic]
    def f(k):
        u = lambda b, r: np.log(max(r[k, 2].sum(), .5) / r[k, 0].sum()) - np.log(max(b[k, 2].sum(), .5) / b[k, 0].sum())
        return u(ob, orr) - u(cb, cr)
    allk = np.arange(len(ids))
    groups = cluster_index(ids)
    bs = [f(resample(groups, rng)) for _ in range(n_boot)]
    return f(allk), np.quantile(bs, [.025, .975]).tolist()


def fmatch(B: dict, R: dict, tg: dict, rng, n_boot=2000):
    """Frequency-matched familiarity excess. Every distinct wrong answer a base model gives in samples 1-8 is put
    in a stratum by how often it occurs there (1, 2, 3, 4+); RLVR/base ratios are measured on samples 9-16. The
    original answer's ratio is compared with the ratio of OTHER wrong answers reweighted to the original answer's
    stratum mix, so both are selected on base behaviour in the same way (answers the base never gives in samples
    1-8, including most original answers, are outside this analysis). Cluster bootstrap by original problem."""
    rows = []  # (item, is_orig, stratum, base hits, base n, rl hits, rl n)
    for k, t in tg.items():
        b1 = [pr for smp, pr, c in B.get(k, []) if smp < 8 and pr and not c]
        b2 = [pr for smp, pr, c in B.get(k, []) if smp >= 8]
        r2 = [pr for smp, pr, c in R.get(k, []) if smp >= 8]
        b2w = [pr for smp, pr, c in B.get(k, []) if smp >= 8 and pr and not c]
        r2w = [pr for smp, pr, c in R.get(k, []) if smp >= 8 and pr and not c]
        if not b2 or not r2:
            continue
        reps = {}
        for pr in b1:
            reps.setdefault(key(pr), [pr, 0])[1] += 1
        for rep, cnt in reps.values():
            rows.append((k, eq(rep, t["orig"]), min(cnt, 4), sum(eq(x, rep) for x in b2w), len(b2),
                         sum(eq(x, rep) for x in r2w), len(r2)))
    if not any(r[1] for r in rows):
        return None
    items = sorted({r[0] for r in rows})
    by_item = defaultdict(list)
    for r in rows:
        by_item[r[0]].append(r)
    groups = cluster_index(items)

    def stat(idx):
        sel = [r for n in idx for r in by_item[items[n]]]
        o = defaultdict(lambda: [0, 0, 0, 0]); x = defaultdict(lambda: [0, 0, 0, 0])
        for _, is_o, st, bh, bn, rh, rn in sel:
            d = (o if is_o else x)[st]
            d[0] += bh; d[1] += bn; d[2] += rh; d[3] += rn
        bo = sum(v[0] for v in o.values())
        if bo == 0:
            return np.nan
        ro_rate = sum(v[2] for v in o.values()) / max(sum(v[3] for v in o.values()), 1)
        bo_rate = bo / max(sum(v[1] for v in o.values()), 1)
        num = den = 0.0
        for st, v in o.items():
            xs = x.get(st)
            if not xs or xs[0] == 0 or v[0] == 0:
                continue
            w = v[0] / bo
            num += w * ((xs[2] / xs[3]) / (xs[0] / xs[1]))
            den += w
        if den == 0 or ro_rate == 0:
            return np.nan
        return np.log(ro_rate / bo_rate) - np.log(num / den)

    est = stat(np.arange(len(items)))
    bs = [stat(resample(groups, rng)) for _ in range(n_boot)]
    return est, np.nanquantile(bs, [.025, .975]).tolist(), sum(1 for r in rows if r[1])


def main():
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    rng = np.random.default_rng(0)
    res = {}
    print(f"{'pair':32s} {'acc b->r':>12s} | {'ORIG cond':>16s} {'ORIG uncond':>18s} | {'sibling unc':>12s} {'modal unc':>11s} {'shuffled unc':>12s} | "
          f"{'excess vs sibling (unc)':>24s} {'excess vs modal (unc)':>22s}")
    cache = {}
    only = os.environ.get("ONLY")  # run a subset and merge into the existing results file
    out_path = ROOT / "results" / f"selection{'' if EXTRACT == 'srl' else '_' + EXTRACT}{'_finished' if FINISHED else ''}.json"
    if only and out_path.exists():
        res.update(json.loads(out_path.read_text()))
    res.pop("SimpleRL Mistral-Small-24B", None) if not only else None
    for name, bstem, rstem in PAIRS:
        if only and only not in name:
            continue
        try:
            B = cache.setdefault(bstem, load(bstem)); R = cache.setdefault(rstem, load(rstem))
        except FileNotFoundError:
            continue
        tg = targets(probs, B)
        acc = lambda d: np.mean([c for v in d.values() for _, _, c in v])
        o = ratio_stats(counts(B, tg, "orig", False), counts(R, tg, "orig", False), rng)
        sib = ratio_stats(counts(B, tg, "sibling", False), counts(R, tg, "sibling", False), rng)
        oh = ratio_stats(counts(B, tg, "orig", True), counts(R, tg, "orig", True), rng)
        mod = ratio_stats(counts(B, tg, "modal", True), counts(R, tg, "modal", True), rng)
        sh = ratio_stats(counts(B, tg, "shuffled", False), counts(R, tg, "shuffled", False), rng)
        fm = fmatch(B, R, tg, rng, 1000)
        es, es_ci = excess(o, sib, rng)
        em, em_ci = excess(oh, mod, rng)
        res[name] = {"acc": [acc(B), acc(R)], "orig": {k: o[k] for k in ("cond", "unc", "cond_ci", "unc_ci", "hits")},
                     "sibling": {k: sib[k] for k in ("cond", "unc", "cond_ci", "unc_ci", "hits")},
                     "modal": {k: mod[k] for k in ("cond", "unc", "cond_ci", "unc_ci", "hits")},
                     "shuffled": {k: sh[k] for k in ("cond", "unc", "cond_ci", "unc_ci", "hits")},
                     "excess_sibling": [es, es_ci], "excess_modal": [em, em_ci], "concentration": concentration(o),
                     "excess_fmatch": None if fm is None else [fm[0], fm[1]], "fmatch_items": None if fm is None else fm[2]}
        f = lambda x, c: f"x{x:.2f} [{c[0]:.2f},{c[1]:.2f}]"
        print(f"{name:32s} {100*acc(B):5.1f}->{100*acc(R):4.1f} | {f(o['cond'],o['cond_ci']):>16s} {f(o['unc'],o['unc_ci']):>18s} | "
              f"x{sib['unc']:>5.2f}      x{mod['unc']:>5.2f}     x{sh['unc']:>5.2f}      | "
              f"{es:+.2f} [{es_ci[0]:+.2f},{es_ci[1]:+.2f}]       {em:+.2f} [{em_ci[0]:+.2f},{em_ci[1]:+.2f}]   "
              f"probs w/ hits {res[name]['concentration']['problems_with_hits']} unc w/o top10 x{res[name]['concentration']['unc_without_top10']:.2f}  "
              + (f"fmatch {fm[0]:+.2f} [{fm[1][0]:+.2f},{fm[1][1]:+.2f}] (n={fm[2]})" if fm else "fmatch n/a"), flush=True)
    out_path.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
