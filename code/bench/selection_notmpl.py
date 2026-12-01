"""Template sensitivity of the original-answer analysis for the two Qwen2.5-Math-7B pairs.

selection.py scores each base model under its RL model's training template. Qwen2.5-Math-7B is much weaker under a
chat template than with the bare question (Liu et al. 2025), so here the base side is the bare-question run
(gcp/gen.py template "none") against the unchanged RL models; everything else is selection.py's computation.
Also the primary pooled estimate (robust_stats.joint_public) with both Qwen2.5-Math-7B bases replaced by the bare-question
run. Writes results/selection_notmpl.json and leaves results/selection.json untouched.

    uv run python bench/selection_notmpl.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as S  # noqa: E402
import robust_stats as RS  # noqa: E402

PAIRS = [("SimpleRL Qwen2.5-Math-7B, templated base", "s1_qmath_base", "s1_qmath_rl"),
         ("SimpleRL Qwen2.5-Math-7B, no-template base", "s3_qmath_notmpl_base", "s1_qmath_rl"),
         ("Oat-Zero Qwen2.5-Math-7B, templated base", "s3_oat_base", "s3_oat_rl"),
         ("Oat-Zero Qwen2.5-Math-7B, no-template base", "s3_qmath_notmpl_base", "s3_oat_rl")]


def main():
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (S.ROOT / "data" / "eval_sets.jsonl").open())}
    rng = np.random.default_rng(0)
    res, cache = {}, {}
    for name, bstem, rstem in PAIRS:
        B = cache.setdefault(bstem, S.load(bstem)); R = cache.setdefault(rstem, S.load(rstem))
        tg = S.targets(probs, B)
        acc = lambda d: float(np.mean([c for v in d.values() for _, _, c in v]))
        o = S.ratio_stats(S.counts(B, tg, "orig", False), S.counts(R, tg, "orig", False), rng)
        sib = S.ratio_stats(S.counts(B, tg, "sibling", False), S.counts(R, tg, "sibling", False), rng)
        oh = S.ratio_stats(S.counts(B, tg, "orig", True), S.counts(R, tg, "orig", True), rng)
        mod = S.ratio_stats(S.counts(B, tg, "modal", True), S.counts(R, tg, "modal", True), rng)
        fm = S.fmatch(B, R, tg, rng, 1000)
        es, es_ci = S.excess(o, sib, rng)
        em, em_ci = S.excess(oh, mod, rng)
        res[name] = {"acc": [acc(B), acc(R)], "orig_unc": [o["unc"], o["unc_ci"]], "sibling_unc": [sib["unc"], sib["unc_ci"]],
                     "modal_unc": [mod["unc"], mod["unc_ci"]], "excess_sibling": [es, es_ci], "excess_modal": [em, em_ci],
                     "excess_fmatch": None if fm is None else [fm[0], fm[1]]}
        f = lambda x, c: f"{x:.2f} [{c[0]:.2f}, {c[1]:.2f}]"
        print(f"{name:44s} acc {100 * acc(B):4.1f}->{100 * acc(R):4.1f}  orig x{f(o['unc'], o['unc_ci'])}  "
              f"sibling x{sib['unc']:.2f}  modal x{mod['unc']:.2f}  excess: sibling {f(es, es_ci)}  modal {f(em, em_ci)}  "
              + (f"fmatch {f(fm[0], fm[1])}" if fm else "fmatch n/a"), flush=True)
    swap = {"SimpleRL Qwen2.5-Math-7B": "s3_qmath_notmpl_base", "Oat-Zero Qwen2.5-Math-7B": "s3_qmath_notmpl_base"}
    res["joint_public_notmpl"] = RS.joint_public(pairs=[(n, swap.get(n, b), r) for n, b, r in RS.PUBLIC])
    (S.ROOT / "results" / "selection_notmpl.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
