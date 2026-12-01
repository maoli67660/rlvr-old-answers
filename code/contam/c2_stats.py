"""C2 statistics: injected half A vs held-out half B, before and after RLVR, against the uninjected R0 runs.

    uv run python contam/c2_stats.py      -> results/c2.json

Per checkpoint group and half: accuracy on originals and perturbations, the original answer's share of all perturbation
responses, and the base model's modal other wrong answer (chosen on the first half of base samples, scored on the
second half of base samples and on all RL samples, as in bench/fresh_controls.py). Seeds are pooled by counts.
Problem bootstrap within each half (2,000 draws); the same draw is used for every group, so contrasts are paired.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from grader import equivalent  # noqa: E402

GROUPS = {"base0": ["fr_q15_base"], "baseC": ["c2_base"], "R0": ["c2ref_r0s1_step60", "c2ref_r0s2_step60"],
          "C30": [f"c2_s{i}_step30" for i in (1, 2, 3)], "C60": [f"c2_s{i}_step60" for i in (1, 2, 3)]}
BASE_OF = {"R0": "base0", "C30": "baseC", "C60": "baseC"}
N_BOOT = 2000

split = json.loads((ROOT / "data/c2/split.json").read_text())
probs = {p["id"]: p for p in map(json.loads, (ROOT / "data/eval_sets_fresh.jsonl").open())}


def load(tag):
    d = {}
    for r in map(json.loads, (ROOT / "results/samples" / f"{tag}.jsonl").open()):
        d.setdefault((probs[r["id"]]["set"], r["id"].split("-")[1]), []).append(r)
    return {k: sorted(v, key=lambda r: r["sample"]) for k, v in d.items()}


def wrong_is(r, ans):
    return ans is not None and not r["correct_srl"] and r.get("pred_srl") is not None and equivalent(r["pred_srl"], ans)


S = {g: [load(t) for t in ts] for g, ts in GROUPS.items()}

# modal other wrong answer per problem, from the first half of each base's samples
modal = {}
for b in ("base0", "baseC"):
    for (s, num), rs in S[b][0].items():
        if s != "fresh_pert":
            continue
        orig = probs[f"fpert-{num}"]["orig_answer"]
        cnt = Counter(r["pred_srl"] for r in rs[:len(rs) // 2]
                      if r.get("pred_srl") and not r["correct_srl"] and not equivalent(r["pred_srl"], orig))
        modal[(b, num)] = cnt.most_common(1)[0][0] if cnt else None


def counts(g, num):
    """[orig n, orig correct, pert n, pert correct, pert orig-answer, scored n, scored orig-answer, scored modal]"""
    b = g if g.startswith("base") else BASE_OF[g]
    orig, m = probs[f"fpert-{num}"]["orig_answer"], modal[(b, num)]
    c = np.zeros(8)
    for d in S[g]:
        o, p = d[("fresh_orig", num)], d[("fresh_pert", num)]
        c[0] += len(o); c[1] += sum(r["correct_srl"] for r in o)
        c[2] += len(p); c[3] += sum(r["correct_srl"] for r in p); c[4] += sum(wrong_is(r, orig) for r in p)
        held = p[len(p) // 2:] if g.startswith("base") else p
        c[5] += len(held); c[6] += sum(wrong_is(r, orig) for r in held); c[7] += sum(wrong_is(r, m) for r in held)
    return c


halves = {h: sorted(split[h]) for h in "AB"}
X = {(g, h): np.array([counts(g, n) for n in halves[h]]) for g in GROUPS for h in "AB"}


def measures(idx):
    """idx: half -> resampled row indices. Returns flat dict of named statistics."""
    s = {k: v[idx[k[1]]].sum(0) for k, v in X.items()}
    out = {}
    for g in GROUPS:
        for h in "AB":
            c = s[(g, h)]
            out[f"{g}_{h}_orig_acc"] = c[1] / c[0]
            out[f"{g}_{h}_pert_acc"] = c[3] / c[2]
            out[f"{g}_{h}_share"] = c[4] / c[2]
        out[f"{g}_share_A_over_B"] = out[f"{g}_A_share"] / out[f"{g}_B_share"]
    for g, b in BASE_OF.items():
        for h in "AB":
            r, q = s[(g, h)], s[(b, h)]
            lo = np.log(max(r[6], .5) / r[5]) - np.log(max(q[6], .5) / q[5])
            lm = np.log(max(r[7], .5) / r[5]) - np.log(max(q[7], .5) / q[5])
            out[f"{g}_{h}_orig_ratio"] = np.exp(lo)       # RL/base, held-out base samples
            out[f"{g}_{h}_modal_ratio"] = np.exp(lm)
            out[f"{g}_{h}_excess"] = np.exp(lo - lm)
            out[f"{g}_{h}_pert_gain"] = out[f"{g}_{h}_pert_acc"] - out[f"{b}_{h}_pert_acc"]
            out[f"{g}_{h}_orig_gain"] = out[f"{g}_{h}_orig_acc"] - out[f"{b}_{h}_orig_acc"]
        out[f"{g}_orig_ratio_A_over_B"] = out[f"{g}_A_orig_ratio"] / out[f"{g}_B_orig_ratio"]
        out[f"{g}_excess_A_over_B"] = out[f"{g}_A_excess"] / out[f"{g}_B_excess"]
        out[f"{g}_pert_gain_A_minus_B"] = out[f"{g}_A_pert_gain"] - out[f"{g}_B_pert_gain"]
        out[f"{g}_gap_A_minus_B"] = (out[f"{g}_A_orig_gain"] - out[f"{g}_A_pert_gain"]) - (out[f"{g}_B_orig_gain"] - out[f"{g}_B_pert_gain"])
    for g in ("C30", "C60"):  # difference-in-differences against the uninjected runs
        out[f"did_{g}_orig_ratio"] = out[f"{g}_orig_ratio_A_over_B"] / out["R0_orig_ratio_A_over_B"]
        out[f"did_{g}_excess"] = out[f"{g}_excess_A_over_B"] / out["R0_excess_A_over_B"]
        out[f"did_{g}_pert_gain"] = out[f"{g}_pert_gain_A_minus_B"] - out["R0_pert_gain_A_minus_B"]
        out[f"did_{g}_gap"] = out[f"{g}_gap_A_minus_B"] - out["R0_gap_A_minus_B"]
    return out


def main():
    full = measures({h: np.arange(len(halves[h])) for h in "AB"})
    rng = np.random.default_rng(2026)
    bs = [measures({h: rng.integers(0, len(halves[h]), len(halves[h])) for h in "AB"}) for _ in range(N_BOOT)]
    res = {k: {"est": float(v), "ci": [float(x) for x in np.percentile([b[k] for b in bs], [2.5, 97.5])]} for k, v in full.items()}
    res["_counts"] = {f"{g}_{h}": {"pert_n": int(X[(g, h)][:, 2].sum()), "pert_orig": int(X[(g, h)][:, 4].sum())} for (g, h) in X}
    (ROOT / "results" / "c2.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if not k.startswith("_") and ("A_over_B" in k or "minus" in k or k.startswith("did")):
            print(f"{k:28s} {v['est']:7.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]")


if __name__ == "__main__":
    main()
