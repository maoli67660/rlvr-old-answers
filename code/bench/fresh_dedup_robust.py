"""robust_stats.joint_fresh with and without the fresh pairs that closely resemble an existing MATH problem.

The excluded pairs are those flagged by bench/fresh_dedup.py (similarity >= threshold), kept from the existing output; their
perturbed problems are dropped from the fresh side only. Pooled over the seven pairs of joint_fresh and over its six
public pairs. Writes results/fresh_dedup_robust.json (read by paper/latex/numcheck/fresh.py).

    uv run python bench/fresh_dedup_robust.py
"""

import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import robust_stats as RS  # noqa: E402

OUT = ROOT / "results" / "fresh_dedup_robust.json"


def run(pairs, drop):
    keep_pairs, keep_load = RS.FRESH_PAIRS, RS.FC.load
    RS.FRESH_PAIRS = pairs
    RS.FC.load = lambda stem, st: {i: v for i, v in keep_load(stem, st).items()
                                   if not (st == "fresh_pert" and i.split("-", 1)[1] in drop)}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return RS.joint_fresh()
    finally:
        RS.FRESH_PAIRS, RS.FC.load = keep_pairs, keep_load


def main():
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    excluded, threshold = prev["excluded_pairs"], prev["threshold"]
    all7 = [p for p in RS.FRESH_PAIRS if "R1" not in p[0] and "public" not in p[0]]
    public6 = [p for p in all7 if "R0" not in p[0]]
    out = {"excluded_pairs": excluded, "threshold": threshold}
    for g, pairs in (("all7", all7), ("public6", public6)):
        out[f"{g}_full"] = run(pairs, set())
        out[f"{g}_dedup"] = run(pairs, set(excluded))
        print(g, {k: f"x{out[f'{g}_full'][k]['est']:.2f} -> x{out[f'{g}_dedup'][k]['est']:.2f}"
                  for k in out[f"{g}_full"] if k != "pairs"}, flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
