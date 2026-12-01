"""Continuous familiarity of each original problem to a base model: Min-K% and Min-K%++ token scores (MLX, local).

Min-K% (Shi et al. 2023): mean log-probability of the k% least likely tokens of the problem text; higher = more
familiar. Min-K%++ (Zhang et al. 2024) standardises each token's log-probability by the mean and standard deviation
of log-probabilities under the model's own next-token distribution, which removes much of the dependence on how
predictable the text is in general. Scores are computed for the MATH-Perturb originals and, as a check that the score
tracks exposure, for the fresh originals that no model has seen.

    uv run python bench/familiarity.py Qwen/Qwen2.5-7B qwen7b
    -> results/familiarity/<short>.json  {id: {"mink": ..., "minkpp": ..., "n_tok": ...}}
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

ROOT = Path(__file__).resolve().parent.parent
K = 0.2


def score(model, tok, text):
    ids = tok.encode(text)
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    x = mx.array(ids)[None]
    logits = model(x)[0, :-1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.array(ids[1:])
    lp = mx.take_along_axis(logp, tgt[:, None], axis=-1)[:, 0]
    p = mx.exp(logp)
    mu = (p * logp).sum(-1)
    sd = mx.sqrt(mx.maximum((p * logp * logp).sum(-1) - mu * mu, 1e-8))
    z = (lp - mu) / sd
    mx.eval(lp, z)
    lp, z = np.array(lp), np.array(z)
    n = max(1, int(len(lp) * K))
    return {"mink": float(np.sort(lp)[:n].mean()), "minkpp": float(np.sort(z)[:n].mean()), "n_tok": len(lp)}


def main(model_path, short):
    out_f = ROOT / "results" / "familiarity" / f"{short}.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out_f.read_text()) if out_f.exists() else {}
    probs = []
    for fn, st in (("eval_sets.jsonl", "math_p_orig"), ("eval_sets_fresh.jsonl", "fresh_orig")):
        probs += [p for p in map(json.loads, (ROOT / "data" / fn).open()) if p["set"] == st]
    model, tok = load(model_path)
    for i, p in enumerate(probs):
        if p["id"] in done:
            continue
        done[p["id"]] = {"set": p["set"], **score(model, tok, p["problem"])}
        if i % 50 == 0:
            out_f.write_text(json.dumps(done))
            print(f"{short}: {i}/{len(probs)}", flush=True)
    out_f.write_text(json.dumps(done))
    for st in ("math_p_orig", "fresh_orig"):
        v = [d for d in done.values() if d["set"] == st]
        print(f"{short} {st}: n={len(v)} mink {np.mean([d['mink'] for d in v]):.3f} minkpp {np.mean([d['minkpp'] for d in v]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
