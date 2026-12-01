"""Dose-response with a continuous familiarity score (mock review 3, W2): within MATH-Perturb, is the familiar-
answer effect larger on originals the base model finds more familiar?

Familiarity = Min-K% (k = 20%) log-probability of the original problem text under the pair's base model
(bench/familiarity.py). Originals are split into terciles of this score within each base. Per tercile and pair:
the RLVR/base ratio of the original answer's share of all responses and the familiarity excess against the
held-out modal answer (selection.py estimators). Pooled = equal-weight mean of pairs' log effects, with one joint
problem bootstrap for all pairs; the trend is top minus bottom tercile.

    uv run python bench/familiarity_dose.py   -> results/familiarity_dose.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as S  # noqa: E402
from robust_stats import cluster_arrays, lr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAM = {"SimpleRL Qwen2.5-Math-7B": "qmath7", "Oat-Zero Qwen2.5-Math-7B": "qmath7", "SimpleRL Qwen2.5-7B": "q7",
       "ORZ Qwen2.5-7B": "q7", "SimpleRL Llama-3.1-8B": "llama8", "SimpleRL DeepSeek-Math-7B": "dsmath7",
       "Self-trained R0 s1 step100": "q15", "Self-trained R1 s1 step100": "q15"}
SCORE = sys.argv[1] if len(sys.argv) > 1 else "mink"


def main(n_boot=3000):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in S.SETS})
    clusters = {n: j for j, n in enumerate(nums)}
    pairs = [p for p in S.PAIRS if p[0] in FAM and (ROOT / "results" / "familiarity" / f"{FAM[p[0]]}.json").exists()]
    A, T = {}, {}
    for name, b, r in pairs:
        A[name] = cluster_arrays(name, b, r, probs, clusters)
        fam = json.loads((ROOT / "results" / "familiarity" / f"{FAM[name]}.json").read_text())
        sc = np.array([fam.get(f"orig-{n}", fam.get(n, {})).get(SCORE, np.nan) for n in nums])
        if np.isnan(sc).all():  # ids of math_p_orig problems
            ids = {k[1].split("-", 1)[1]: k[1] for k in probs if k[0] == "math_p_orig"}
            sc = np.array([fam.get(ids.get(n, ""), {}).get(SCORE, np.nan) for n in nums])
        q = np.nanquantile(sc, [1 / 3, 2 / 3])
        T[name] = np.where(np.isnan(sc), -1, np.digitize(sc, q))  # 0 low .. 2 high familiarity
    rng = np.random.default_rng(4)

    def stat(k):
        out = []
        for t in (0, 1, 2):
            o, e = [], []
            for n in A:
                kk = k[T[n][k] == t]
                o.append(lr(A[n]["orig"], kk)); e.append(lr(A[n]["orig_h"], kk) - lr(A[n]["modal"], kk))
            out += [np.mean(o), np.mean(e)]
        return out + [out[4] - out[0], out[5] - out[1]]
    allk = np.arange(len(nums))
    est = stat(allk)
    bs = np.array([stat(rng.integers(0, len(nums), len(nums))) for _ in range(n_boot)])
    labs = [f"{m}_t{t}" for t in ("low", "mid", "high") for m in ("orig", "excess_modal")] + ["orig_high_over_low", "excess_high_over_low"]
    res = {"score": SCORE, "pairs": list(A), "pooled": {l: {"est": float(np.exp(est[j])), "ci": np.exp(np.quantile(bs[:, j], [.025, .975])).tolist()} for j, l in enumerate(labs)}}
    per = {}
    for n in A:
        per[n] = [float(np.exp(lr(A[n]["orig"], allk[T[n] == t]))) for t in (0, 1, 2)]
    res["per_pair_orig"] = per
    for l, v in res["pooled"].items():
        print(f"{l:22s} x{v['est']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]")
    for n, v in per.items():
        print(f"  {n:30s} orig ratio by tercile low/mid/high: " + " ".join(f"{x:.2f}" for x in v))
    (ROOT / "results" / f"familiarity_dose{'' if SCORE == 'mink' else '_' + SCORE}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
