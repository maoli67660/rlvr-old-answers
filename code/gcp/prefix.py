"""Prefix-completion contamination audit with vLLM (same protocol as contam/prefix_completion.py, which
runs MLX on the Mac and cannot hold 24B-32B models): feed the first 60% of each MATH-Perturb original's
words, decode greedily for 1.5x the remainder's tokens + 8, and store the record fields that
paper/make_figures.py and bench/memo_link.py read. Run by gcp/gen.py for jobs with "mode": "prefix".
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "contam"))


def split_problem(text: str, ratio: float) -> tuple[str, str]:
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    k = max(1, round(len(spans) * ratio))
    cut = spans[k - 1][1]
    return text[:cut], text[cut:]


def run_job(job: dict, cfg: dict, probs: list[dict], out: Path, templates: dict):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    path = out / f"{job['tag']}.jsonl"
    if path.exists() and path.stat().st_size > 0:
        print(f"[{job['tag']}] exists, skipping", flush=True)
        return
    llm = LLM(model=job["model"], tokenizer=job.get("tokenizer"), dtype=cfg.get("dtype", "bfloat16"),
              max_model_len=2048, gpu_memory_utilization=0.92, seed=0,
              kv_cache_dtype=job.get("kv_cache_dtype", "auto"), quantization=job.get("quantization"))
    tok = llm.get_tokenizer()
    items, prompts, params = [], [], []
    for p in probs:
        if p["set"] != "math_p_orig":
            continue
        prefix, rest = split_problem(p["problem"], 0.6)
        ref = rest.split()
        if not ref:
            continue
        items.append((p, rest, len(ref)))
        prompts.append(TokensPrompt(prompt_token_ids=tok.encode(prefix)))
        params.append(SamplingParams(temperature=0, max_tokens=int(len(tok.encode(rest, add_special_tokens=False)) * 1.5) + 8))
    t0 = time.time()
    outs = llm.generate(prompts, params, use_tqdm=False)
    part = path.with_suffix(".part")
    with part.open("w") as f:
        for (p, rest, n_ref), o in zip(items, outs):
            f.write(json.dumps({"model": job["model"], "group": "math_p_orig", "id": p["id"], "ratio": 0.6,
                                "n_ref_words": n_ref, "ref": rest, "gen": o.outputs[0].text}) + "\n")
    part.rename(path)
    print(f"[{job['tag']}] {len(items)} completions in {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)
