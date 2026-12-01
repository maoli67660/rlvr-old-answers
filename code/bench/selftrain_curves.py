"""Familiar-answer and plausible-control rates for every self-trained checkpoint (shares of ALL responses,
RL/base ratio, problem bootstrap), for Figure 5. Uses the same targets as bench/selection.py.

    uv run python bench/selftrain_curves.py   -> results/selftrain_curves.json
"""

import json
from pathlib import Path

import numpy as np

import selection as S

ROOT = Path(__file__).resolve().parent.parent
RUNS = ["r0_s1", "r0_s2", "r1_s1", "r1_s2", "r2_s1", "r3_s1"]


def main():
    probs = {(p["set"], p["id"]): p for p in map(json.loads, (ROOT / "data" / "eval_sets.jsonl").open())}
    rng = np.random.default_rng(0)
    B = S.load("t1_base")
    tg = S.targets(probs, B)
    base = {w: S.counts(B, tg, w, w == "modal") for w in ("orig", "modal", "sibling")}
    base_half = S.counts(B, tg, "orig", True)
    out = {}
    for run in RUNS:
        for step in range(10, 101, 10):
            stem = f"st_{run}_step{step}"
            if not (ROOT / "results" / "samples" / f"{stem}.jsonl").exists():
                continue
            R = S.load(stem)
            o = S.ratio_stats(base["orig"], S.counts(R, tg, "orig", False), rng, 1000)
            m = S.ratio_stats(base["modal"], S.counts(R, tg, "modal", True), rng, 1000)
            sb = S.ratio_stats(base["sibling"], S.counts(R, tg, "sibling", False), rng, 1000)
            oh = S.ratio_stats(base_half, S.counts(R, tg, "orig", True), rng, 1000)
            em, em_ci = S.excess(oh, m, rng, 1000)
            acc = float(np.mean([c for v in R.values() for _, _, c in v]))
            out[stem] = {"run": run, "step": step, "acc": acc, "orig": o["unc"], "orig_ci": o["unc_ci"],
                         "modal": m["unc"], "sibling": sb["unc"], "excess_modal": em, "excess_modal_ci": em_ci}
            print(f"{stem:20s} acc {100*acc:5.1f}  orig x{o['unc']:.2f} [{o['unc_ci'][0]:.2f},{o['unc_ci'][1]:.2f}]  "
                  f"sibling x{sb['unc']:.2f}  modal x{m['unc']:.2f}  excess(modal) {em:+.2f} [{em_ci[0]:+.2f},{em_ci[1]:+.2f}]", flush=True)
    (ROOT / "results" / "selftrain_curves.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
