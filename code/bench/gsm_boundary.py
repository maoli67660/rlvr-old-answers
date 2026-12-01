"""Boundary check on GSM-Symbolic: does RLVR raise the original-answer rate when answers are small numbers?

Same statistic as bench/recipe2.py (share of wrong answers equal to the original GSM8K answer; RL/base ratio with a
problem-level bootstrap CI) and its shuffled control, on the 500 GSM-Symbolic instances (set "gsym") for the four
SimpleRL pairs. Reconstructed for the supplement; reproduces results/gsm_regurg.json exactly.

    python bench/gsm_boundary.py      -> results/gsm_regurg.json
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe2 as R  # noqa: E402
from grader import equivalent  # noqa: E402

R.SETS = ("gsym",)
PAIRS = [("Qwen2.5-Math-7B", "s3_gsm_qmath_base", "s3_gsm_qmath_rl"), ("Qwen2.5-7B", "s3_gsm_qwen7b_base", "s3_gsm_qwen7b_rl"),
         ("Llama-3.1-8B", "s3_gsm_llama_base", "s3_gsm_llama_rl"), ("DeepSeek-Math-7B", "s3_gsm_ds_base", "s3_gsm_ds_rl")]


def main():
    probs = {p["id"]: p for p in map(json.loads, (R.ROOT / "data" / "eval_sets.jsonl").open())}
    ids = [i for i, p in probs.items() if p["set"] == "gsym"]
    rng, shuffle = random.Random(0), {}
    for i in ids:  # derangement: each problem gets another problem's original answer
        j = rng.choice(ids)
        while j == i or equivalent(probs[j]["orig_answer"], probs[i]["orig_answer"]) \
                or equivalent(probs[j]["orig_answer"], probs[i]["answer"]):
            j = rng.choice(ids)
        shuffle[i] = probs[j]["orig_answer"]
    out = {}
    for name, b, r in PAIRS:
        for v in ("srl", "shuffled"):
            res = R.boot(R.per_problem(b, probs, v, shuffle), R.per_problem(r, probs, v, shuffle))
            out[f"{name}|{v}"] = res
            print(f"{name:18s} {v:9s} x{res['ratio']:.2f} [{res['ci'][0]:.2f}, {res['ci'][1]:.2f}]  hits {res['hits']}")
    (R.ROOT / "results" / "gsm_regurg.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
