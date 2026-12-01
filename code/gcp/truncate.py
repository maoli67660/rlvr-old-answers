"""Mid-reasoning probe: which answer is a model heading for, part-way through its own reasoning?

For each sampled response to a perturbed problem (the model's own, from the main sampling run), keep the
first f of its tokens (f in cfg["fracs"]), append "\n\nThe final answer is $\\boxed{" and score the same
three completions as the answer-prior probe (gcp/prior.py): the original answer, the new correct answer
and a control answer from another problem. f = 0 is the prior probe itself. Comparing how the
original-vs-new margin moves with f in the base and RL model shows whether RLVR's pull toward the familiar
answer builds up while the model reasons. Run by gcp/gen.py when config "mode" is "truncate".

Job fields: model, template, tag, samples (gs:// path to that model's raw sample jsonl), optional tokenizer.
"""

import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from prior import PROBE, candidates


def run_job(job: dict, cfg: dict, probs: list[dict], out: Path, templates: dict):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    path = out / f"{job['tag']}.jsonl"
    if path.exists() and path.stat().st_size > 0:
        print(f"[{job['tag']}] exists, skipping", flush=True)
        return
    local = out / f"_{job['tag']}_samples.jsonl"
    subprocess.run(["gcloud", "storage", "cp", "-q", job["samples"], str(local)], check=True)
    per = cfg.get("samples_per_problem", 2)
    first = cfg.get("first_sample", 0)  # >0 extends an earlier run with further samples of the same responses
    resp = defaultdict(list)  # (set, id) -> [(sample, text)]
    for line in local.open():
        r = json.loads(line)
        if r["set"] in ("math_p_simple", "math_p_hard") and first <= r["sample"] < per:
            resp[(r["set"], r["id"])].append((r["sample"], r["response"]))
    local.unlink()

    maxlen = cfg.get("max_model_len", 4096)
    llm = LLM(model=job["model"], tokenizer=job.get("tokenizer"), dtype=cfg.get("dtype", "bfloat16"),
              max_model_len=maxlen, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    tmpl = templates[job["template"]]
    probe_ids = tok.encode("\n\n" + PROBE, add_special_tokens=False)
    prompts, meta = [], []
    for c in candidates(probs, cfg.get("seed", 0)):
        if c["set"] == "math_p_orig":
            continue
        head = tok.encode(tmpl.format(input=c["problem"]))
        conts = {k: tok.encode(str(a) + "}", add_special_tokens=False) for k, a in c["cands"].items()}
        for sample, text in resp[(c["set"], c["id"])]:
            body = tok.encode(text, add_special_tokens=False)
            for f in cfg["fracs"]:
                prefix = head + body[:int(f * len(body))] + probe_ids
                for kind, cont in conts.items():
                    ids = prefix + cont
                    if len(ids) >= maxlen:
                        continue
                    prompts.append(TokensPrompt(prompt_token_ids=ids))
                    meta.append((c["set"], c["id"], sample, f, kind, len(prefix), len(cont), len(body)))
    print(f"[{job['tag']}] {len(prompts)} prefixes to score", flush=True)
    t0 = time.time()
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
    part = path.with_suffix(".part")  # renamed only when complete, so a preempted VM redoes the job
    with part.open("w") as fo:
        for c0 in range(0, len(prompts), 2000):  # chunks keep host memory for prompt logprobs bounded
            outs = llm.generate(prompts[c0:c0 + 2000], sp, use_tqdm=False)
            for (s, pid, sample, f, kind, npre, ncont, nbody), o in zip(meta[c0:c0 + 2000], outs):
                ids = o.prompt_token_ids
                lp = sum(o.prompt_logprobs[pos][ids[pos]].logprob for pos in range(npre, npre + ncont))
                fo.write(json.dumps({"tag": job["tag"], "set": s, "id": pid, "sample": sample, "frac": f,
                                     "cand": kind, "logp": lp, "n_resp_tokens": nbody}) + "\n")
            print(f"[{job['tag']}] {min(c0 + 2000, len(prompts))}/{len(prompts)} scored, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    part.rename(path)
