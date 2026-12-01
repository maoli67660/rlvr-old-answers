"""Prefix-completion memorization test (after Wu et al., arXiv 2507.10532).

Feed the first `ratio` of each problem's words to a *base* model with greedy
decoding and compare its continuation with the true remainder.

    uv run python contam/prefix_completion.py --model Qwen/Qwen2.5-Math-7B
"""

import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import generate, load

ROOT = Path(__file__).resolve().parent.parent
SETS = ROOT / "data" / "prefix_sets.jsonl"


def norm_words(s: str) -> list[str]:
    return re.sub(r"\s+", " ", s).strip().split(" ") if s.strip() else []


def lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: list[str], ref: list[str]) -> float:
    if not pred or not ref:
        return 0.0
    l = lcs_len(pred, ref)
    if l == 0:
        return 0.0
    p, r = l / len(pred), l / len(ref)
    return 2 * p * r / (p + r)


def split_problem(text: str, ratio: float) -> tuple[str, str]:
    # Split on whitespace so the prefix keeps the original spacing.
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    k = max(1, round(len(spans) * ratio))
    cut = spans[k - 1][1]
    return text[:cut], text[cut:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local path")
    ap.add_argument("--name", default="", help="name for results (default: --model)")
    ap.add_argument("--ratios", default="0.6,0.8")
    ap.add_argument("--groups", default="")
    ap.add_argument("--limit", type=int, default=0, help="max problems per group (0 = all)")
    args = ap.parse_args()

    ratios = [float(r) for r in args.ratios.split(",")]
    groups = set(args.groups.split(",")) if args.groups else None
    probs = [json.loads(l) for l in SETS.open()]
    if groups:
        probs = [p for p in probs if p["group"] in groups]
    if args.limit:
        kept, seen = [], {}
        for p in probs:
            if seen.get(p["group"], 0) < args.limit:
                kept.append(p)
                seen[p["group"]] = seen.get(p["group"], 0) + 1
        probs = kept

    name = args.name or args.model
    out = ROOT / "results" / "prefix" / (name.replace("/", "__") + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            r = json.loads(l)
            done.add((r["id"], r["ratio"]))

    model, tok = load(args.model)
    t0, n_new = time.time(), 0
    with out.open("a") as f:
        for p in probs:
            for ratio in ratios:
                if (p["id"], ratio) in done:
                    continue
                prefix, rest = split_problem(p["text"], ratio)
                ref = norm_words(rest)
                if not ref:
                    continue
                n_ref_tok = len(tok.encode(rest, add_special_tokens=False))
                gen = generate(model, tok, prompt=tok.encode(prefix),
                               max_tokens=int(n_ref_tok * 1.5) + 8, verbose=False)
                pred = norm_words(gen)[: len(ref)]
                rec = {"model": name, "group": p["group"], "id": p["id"],
                       "ratio": ratio, "n_ref_words": len(ref),
                       "exact": pred == ref, "rouge_l": round(rouge_l(pred, ref), 4),
                       "ref": rest, "gen": gen}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_new += 1
                if n_new % 50 == 0:
                    print(f"{n_new} done, {time.time() - t0:.0f}s", flush=True)
    print(f"finished {n_new} new completions in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
