"""Template sensitivity of the frequency-matched regression (freq_regression.py) for the two Qwen2.5-Math-7B pairs.

freq_regression.pairs() with the base side of both Qwen2.5-Math-7B pairs replaced by the bare-question run
(gcp/gen.py template "none"), as selection_notmpl.py does for the sibling and modal excesses. Same 1000 shared problem
draws as freq_regression.pairs (default_rng(0)) for single pairs and as freq_regression.contrasts (default_rng(2)) for
the pooled estimate (mean of log coefficients over the six public pairs, joint bootstrap), so the templated rows
reproduce results/freq_regression.json (pairs; contrasts.loro 'all six', the primary estimate in Table 1). Strata model only. Writes results/freqreg_notmpl.json.

    uv run python bench/freqreg_notmpl.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_regression as F  # noqa: E402
from robust_stats import PUBLIC  # noqa: E402

NOTMPL = "s3_qmath_notmpl_base"
MATH7B = ("SimpleRL Qwen2.5-Math-7B", "Oat-Zero Qwen2.5-Math-7B")


def main(n_boot=1000):
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (F.ROOT / "data" / "eval_sets.jsonl").open())}
    nums = sorted({k[1].split("-", 1)[1] for k in probs if k[0] in F.S.SETS})
    rng = np.random.default_rng(0)
    draws = [rng.choice(nums, len(nums)) for _ in range(n_boot)]  # as freq_regression.pairs
    rng2 = np.random.default_rng(2)
    draws2 = [rng2.choice(nums, len(nums)) for _ in range(n_boot)]  # as freq_regression.contrasts
    cache, est, bs, bs2 = {}, {}, {}, {}
    runs = [(name, bstem, rstem, "templated") for name, bstem, rstem in PUBLIC]
    runs += [(name, NOTMPL, rstem, "no template") for name, bstem, rstem in PUBLIC if name in MATH7B]
    for name, bstem, rstem, lab in runs:
        d = F.pair_design(probs, bstem, rstem, cache)
        est[(name, lab)] = np.array(F.coefs(d))
        bs[(name, lab)] = np.array([F.coefs(d, F.item_weights(d["items"], dr)) for dr in draws])
        bs2[(name, lab)] = np.array([F.coefs(d, F.item_weights(d["items"], dr)) for dr in draws2])
        print(f"{name:28s} {lab:12s} orig x{np.exp(est[(name, lab)][0]):.2f}", flush=True)
    q = lambda e, b: [float(np.exp(e)), np.exp(np.nanquantile(b, [.025, .975])).tolist()]
    out = {"pairs": {f"{n}, {lab}": {"orig": q(est[(n, lab)][0], bs[(n, lab)][:, 0]),
                                     "orig_vs_sib": q(est[(n, lab)][1], bs[(n, lab)][:, 1])} for n, lab in est}}
    for lab in ("templated", "no template"):
        keys = [(n, "no template" if lab == "no template" and n in MATH7B else "templated") for n, _, _ in PUBLIC]
        e = np.mean([est[k] for k in keys], axis=0)
        b = np.nanmean([bs2[k] for k in keys], axis=0)
        out[f"pooled_public, {lab}"] = {"orig": q(e[0], b[:, 0]), "orig_vs_sib": q(e[1], b[:, 1])}
    for k, v in out.items():
        if k.startswith("pooled"):
            print(f"{k:28s} orig x{v['orig'][0]:.2f} {np.round(v['orig'][1], 2).tolist()}", flush=True)
        else:
            for n, r in v.items():
                print(f"{n:42s} orig x{r['orig'][0]:.2f} {np.round(r['orig'][1], 2).tolist()}", flush=True)
    (F.ROOT / "results" / "freqreg_notmpl.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
