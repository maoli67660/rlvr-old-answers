"""Second-recipe check: does the original-answer amplification hold for ORZ and Oat-Zero too?

Same statistic as the paper's main result (share of wrong answers on MATH-Perturb that equal the
original answer; RL/base ratio with a problem-level bootstrap CI), plus three robustness variants:
  tag       - answer read from the last <answer>...</answer> (ORZ's own format) when there is no \\boxed{}
  no-trunc  - truncated responses dropped (ORZ-RL truncates 16% of the time)
  shuffled  - control: share of wrong answers equal to a DIFFERENT problem's original answer

    uv run python bench/recipe2.py
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grader import equivalent, equivalent_gold, last_boxed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETS = ("math_p_simple", "math_p_hard")
PAIRS = [("SimpleRL Qwen2.5-Math-7B", "s1_qmath_base", "s1_qmath_rl"),
         ("SimpleRL Qwen2.5-7B", "s1_qwen7b_base", "s1_qwen7b_rl"),
         ("SimpleRL Llama-3.1-8B", "s1_llama8b_base_all", "s1_llama8b_rl_all"),
         ("SimpleRL DeepSeek-Math-7B", "s2_ds_base_all", "s2_ds_rl_all"),
         ("Oat-Zero (Qwen2.5-Math-7B)", "s3_oat_base", "s3_oat_rl"),
         ("ORZ (Qwen2.5-7B)", "s3_orz_base", "s3_orz_rl")]


def tag_answer(resp: str) -> str | None:
    b = last_boxed(resp)
    if b is not None:
        return b
    i = resp.rfind("<answer>")
    if i < 0:
        return None
    a = resp[i + 8:].split("</answer>")[0].strip().strip("$").strip().rstrip(".")
    return a or None


def per_problem(stem: str, probs: dict, variant: str, shuffle: dict) -> dict:
    """problem_id -> [n, wrong, hits]"""
    d = defaultdict(lambda: [0, 0, 0])
    for line in (ROOT / "results" / "samples" / f"{stem}.jsonl").open():
        r = json.loads(line)
        if r["set"] not in SETS or (variant == "no-trunc" and r["truncated"]):
            continue
        p = probs[r["id"]]
        if variant == "tag":
            pred = r["pred_tag"] if "pred_tag" in r else tag_answer(r["response"])
            correct = equivalent_gold(pred, p["answer"])
            hit = (not correct) and equivalent(pred, p["orig_answer"])
        elif variant == "shuffled":
            correct = r["correct_srl"]
            hit = (not correct) and equivalent(r["pred_srl"], shuffle[r["id"]])
        else:
            correct, hit = r["correct_srl"], bool(r.get("orig_answer_hit_srl"))
        x = d[r["id"]]
        x[0] += 1
        x[1] += not correct
        x[2] += hit
    return d


def boot(base: dict, rl: dict, n_boot: int = 4000, seed: int = 0) -> dict:
    ids = sorted(set(base) & set(rl))
    B, R = np.array([base[i] for i in ids], float), np.array([rl[i] for i in ids], float)
    rate = lambda X: X[:, 2].sum() / max(X[:, 1].sum(), 1)
    rng = np.random.default_rng(seed)
    bs = np.array([(rate(B[k]), rate(R[k])) for k in (rng.integers(0, len(ids), len(ids)) for _ in range(n_boot))])
    ratio = bs[:, 1] / np.where(bs[:, 0] > 0, bs[:, 0], np.nan)
    acc = lambda X: 1 - X[:, 1].sum() / X[:, 0].sum()
    return {"acc_base": acc(B), "acc_rl": acc(R), "base": rate(B), "rl": rate(R),
            "hits": (int(B[:, 2].sum()), int(R[:, 2].sum())),
            "ratio": rate(R) / rate(B) if rate(B) else float("nan"),
            "ci": np.nanquantile(ratio, [0.025, 0.975]).tolist()}


def main():
    probs = {p["id"]: p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    shuffle = {}
    for s in SETS:  # derangement within a set: each problem gets another problem's original answer
        ids = [i for i, p in probs.items() if p["set"] == s]
        rng = random.Random(0)
        for i in ids:
            j = rng.choice(ids)
            while j == i or equivalent(probs[j]["orig_answer"], probs[i]["orig_answer"]) \
                    or equivalent(probs[j]["orig_answer"], probs[i]["answer"]):
                j = rng.choice(ids)
            shuffle[i] = probs[j]["orig_answer"]
    out = {}
    print(f"{'pair':28s} {'variant':9s} {'acc base->RL':>14s} {'orig-ans among errors base -> RL':>34s} {'hits':>11s} {'ratio [95% CI]':>22s}")
    for name, b, r in PAIRS:
        for v in ("srl", "tag", "no-trunc", "shuffled"):
            res = boot(per_problem(b, probs, v, shuffle), per_problem(r, probs, v, shuffle))
            out[f"{name}|{v}"] = res
            print(f"{name:28s} {v:9s} {100 * res['acc_base']:5.1f}->{100 * res['acc_rl']:5.1f}% "
                  f"{100 * res['base']:15.2f}% -> {100 * res['rl']:5.2f}%   {res['hits'][0]:4d}/{res['hits'][1]:<4d} "
                  f"x{res['ratio']:.2f} [{res['ci'][0]:.2f}, {res['ci'][1]:.2f}]")
        print()
    (ROOT / "results" / "recipe2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
