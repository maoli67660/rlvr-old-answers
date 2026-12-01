"""Analyse the mid-reasoning probe (gcp/truncate.py output) against the no-reasoning prior probe.

For each base/RL pair and truncation point f (0 = answer-prior probe, gcp/prior.py), margin =
logP(original answer) - logP(new answer) after "The final answer is \\boxed{". Reports the mean margin
for base and RL and the RL - base shift with a problem-level bootstrap CI (samples of a problem move
together). A shift that grows with f means the pull toward the familiar answer builds up while reasoning.

    uv run python bench/trunc_analysis.py results/gcp/trunc
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAIRS = [("Qwen2.5-Math-7B", "qmath"), ("Qwen2.5-7B", "qwen7b"), ("Llama-3.1-8B", "llama"),
         ("DeepSeek-Math-7B", "ds"), ("Qwen2.5-1.5B", "q15")]
PRIOR_TAG = {"qmath": "qmath", "qwen7b": "qwen7b", "llama": "llama", "ds": "ds"}


def margins(path: Path) -> dict:
    """(frac, problem) -> list of margins over samples"""
    lp = defaultdict(dict)
    for line in path.open():
        r = json.loads(line)
        lp[(r["frac"], r["set"], r["id"], r["sample"])][r["cand"]] = r["logp"]
    out = defaultdict(list)
    for (f, s, i, _), d in lp.items():
        if "orig" in d and "new" in d:
            out[(f, (s, i))].append(d["orig"] - d["new"])
    return out


def prior_margins(path: Path) -> dict:
    lp = defaultdict(dict)
    for line in path.open():
        r = json.loads(line)
        if r["set"] in ("math_p_simple", "math_p_hard"):
            lp[(r["set"], r["id"])][r["cand"]] = r["logp"]
    return {(0.0, k): [d["orig"] - d["new"]] for k, d in lp.items() if "orig" in d and "new" in d}


GRADED = {"qmath": ("s1_qmath_base", "s1_qmath_rl"), "qwen7b": ("s1_qwen7b_base", "s1_qwen7b_rl"),
          "llama": ("s1_llama8b_base_all", "s1_llama8b_rl_all"), "ds": ("s2_ds_base_all", "s2_ds_rl_all"),
          "q15": ("t1_base", "t1_public_rl")}


def outcomes(stem: str) -> dict:
    """(set, id, sample) -> 'orig' | 'correct' | 'other' (final answer, SimpleRL grading)"""
    o = {}
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] in ("math_p_simple", "math_p_hard") and r["sample"] < 8:
            o[(r["set"], r["id"], r["sample"])] = ("orig" if r.get("orig_answer_hit_srl") else
                                                   "correct" if r["correct_srl"] else "other")
    return o


def per_response(path: Path) -> dict:
    """(set, id, sample) -> {frac: margin}; also reads the 8-sample extension trunc8_* next to trunc_*"""
    lp = defaultdict(dict)
    ext = path.with_name(path.name.replace("trunc_", "trunc8_"))
    lines = list(path.open()) + (list(ext.open()) if ext.exists() else [])
    for line in lines:
        r = json.loads(line)
        lp[(r["set"], r["id"], r["sample"], r["frac"])][r["cand"]] = r["logp"]
    out = defaultdict(dict)
    for (s, i, smp, f), d in lp.items():
        if "orig" in d and "new" in d:
            out[(s, i, smp)][f] = d["orig"] - d["new"]
    return out


def by_outcome(root: Path, n_boot: int = 2000):
    """Margin at f = 0.25 / 0.5 / 0.75 by how each response ended (original answer, other wrong answer, correct),
    with problem-bootstrap CIs on the RL - base difference for original-ending responses, and the pull-back rate:
    among responses that favour the NEW answer half-way (margin < 0 at f = 0.5), the share ending on the original."""
    rng = np.random.default_rng(1)
    print("\nBy final outcome: mean margin at f = 0.25 / 0.5 / 0.75 (n responses)")
    print(f"{'pair':17s} {'side':4s} {'orig-ending':>26s} {'other-wrong-ending':>26s} {'correct':>22s} {'pull-back':>16s}")
    res = {}
    for name, t in PAIRS:
        if t not in GRADED or not all((root / f"trunc_{t}_{x}.jsonl").exists() for x in ("base", "rl")):
            continue
        per = {}
        for side, stem in zip(("base", "RL"), GRADED[t]):
            M, O = per_response(root / f"trunc_{t}_{side.lower()}.jsonl"), outcomes(stem)
            row = {}
            for cat in ("orig", "other", "correct"):
                ks = [k for k in M if O.get(k) == cat and all(f in M[k] for f in (0.25, 0.5, 0.75))]
                row[cat] = (ks, [float(np.mean([M[k][f] for k in ks])) if ks else float("nan") for f in (0.25, 0.5, 0.75)])
            mid_new = [k for k in M if 0.5 in M[k] and M[k][0.5] < 0 and k in O]
            row["pullback"] = (sum(O[k] == "orig" for k in mid_new) / max(len(mid_new), 1), len(mid_new))
            # share of original-ending responses that still favoured the NEW answer half-way (late reversions)
            oe = [k for k in M if O.get(k) == "orig" and 0.5 in M[k]]
            row["reverted"] = (sum(M[k][0.5] < 0 for k in oe) / max(len(oe), 1), len(oe))
            # share of ALL responses already favouring the original answer at 25% (how many start that way)
            allk = [k for k in M if 0.25 in M[k] and k in O]
            row["start_orig"] = (sum(M[k][0.25] > 0 for k in allk) / max(len(allk), 1), len(allk))
            per[side] = (row, M)
        # bootstrap the RL - base difference of the mean f=0.25 margin among original-ending responses, by problem
        def by_prob(side):
            row, M = per[side]
            d = defaultdict(list)
            for k in row["orig"][0]:
                d[k[:2]].append(M[k][0.25])
            return d
        db, dr = by_prob("base"), by_prob("RL")
        pb, pr = list(db), list(dr)
        diffs = []
        for _ in range(n_boot):
            sb = [v for i in rng.integers(0, len(pb), len(pb)) for v in db[pb[i]]] if pb else [np.nan]
            sr = [v for i in rng.integers(0, len(pr), len(pr)) for v in dr[pr[i]]] if pr else [np.nan]
            diffs.append(np.mean(sr) - np.mean(sb))
        lo, hi = np.nanquantile(diffs, [.025, .975])
        for side in ("base", "RL"):
            row = per[side][0]
            fmt = lambda v: "/".join(f"{x:+.1f}" for x in v[1]) + f" ({len(v[0])})"
            print(f"{name:17s} {side:4s} {fmt(row['orig']):>26s} {fmt(row['other']):>26s} {fmt(row['correct']):>22s} "
                  f"{100 * row['pullback'][0]:5.2f}% of {row['pullback'][1]:4d}  reverted {100 * row['reverted'][0]:4.1f}% of {row['reverted'][1]}"
                  f"  start-orig {100 * row['start_orig'][0]:4.1f}% of {row['start_orig'][1]}")
        dm = per["RL"][0]["orig"][1][0] - per["base"][0]["orig"][1][0]
        print(f"{'':17s} RL-base, orig-ending margin at 0.25: {dm:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        res[name] = {s2: {c: {"n": len(per[s2][0][c][0]), "traj": per[s2][0][c][1]} for c in ("orig", "other", "correct")}
                     | {"pullback": per[s2][0]["pullback"], "reverted": per[s2][0]["reverted"],
                        "start_orig": per[s2][0]["start_orig"]} for s2 in ("base", "RL")}
        res[name]["diff_orig_025"] = [float(dm), [float(lo), float(hi)]]
    (root / "trunc_outcomes.json").write_text(json.dumps(res, indent=1))


def main(root: str, n_boot: int = 2000):
    root = Path(root)
    rng = np.random.default_rng(0)
    out = {}
    print(f"{'pair':17s} {'f':>5s} {'n':>4s} {'margin base':>12s} {'margin RL':>10s} {'shift RL-base [95% CI]':>26s} "
          f"{'P(orig>new) base->RL':>22s}")
    for name, t in PAIRS:
        fb, fr = root / f"trunc_{t}_base.jsonl", root / f"trunc_{t}_rl.jsonl"
        if not (fb.exists() and fr.exists()):
            continue
        B, R = margins(fb), margins(fr)
        pb, pr = ROOT / "results/gcp/prior" / f"prior_{PRIOR_TAG.get(t, t)}_base.jsonl", \
            ROOT / "results/gcp/prior" / f"prior_{PRIOR_TAG.get(t, t)}_rl.jsonl"
        if pb.exists() and pr.exists():
            B.update(prior_margins(pb)); R.update(prior_margins(pr))
        for f in sorted({k[0] for k in B}):
            ids = sorted({k[1] for k in B if k[0] == f} & {k[1] for k in R if k[0] == f})
            mb = np.array([np.mean(B[(f, i)]) for i in ids]); mr = np.array([np.mean(R[(f, i)]) for i in ids])
            d = mr - mb
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            gb = np.mean([np.mean(np.array(B[(f, i)]) > 0) for i in ids]); gr = np.mean([np.mean(np.array(R[(f, i)]) > 0) for i in ids])
            out[f"{name}|{f}"] = {"n": len(ids), "base": float(mb.mean()), "rl": float(mr.mean()), "shift": float(d.mean()),
                                  "ci": [float(lo), float(hi)], "p_base": float(gb), "p_rl": float(gr)}
            print(f"{name:17s} {f:5.2f} {len(ids):4d} {mb.mean():+12.2f} {mr.mean():+10.2f}   {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]"
                  f"   {100 * gb:6.1f}% -> {100 * gr:5.1f}%")
        print()
    (root / "trunc_summary.json").write_text(json.dumps(out, indent=1))
    by_outcome(root)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/gcp/trunc")
