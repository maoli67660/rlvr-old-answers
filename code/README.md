# Code and intermediate results

This directory has the code behind every number in the paper, plus the files that code reads. All paths are relative to this directory. Run each command from here.

There are two levels of reproduction:

- **Analyses (CPU).** Every table, figure and statistic can be recomputed from the shipped graded samples (`results/samples/`) and probe outputs.
- **Generation (GPU, or Apple silicon via MLX).** These scripts sampled responses, ran the probes, and trained the models. They are included with their exact configurations so the setup can be inspected and rerun. Rerunning them needs the public models from the Hugging Face Hub and, for training, one A100 80GB per run.

## Setup

```
uv sync                    # or: pip install -e .   (Python 3.12; pinned versions in pyproject.toml)
```

## 1. Reproducing the analyses

Run these in order. Each script overwrites the result file named next to it.

| Command | Writes | Used for |
|---|---|---|
| `python bench/selection.py` | `results/selection.json` | familiar-answer ratios, sibling/modal/shuffled controls, familiarity excess |
| `EXTRACT=strict python bench/selection.py` | `results/selection_strict.json` | strict answer extraction (robustness appendix) |
| `FINISHED=1 python bench/selection.py` | `results/selection_finished.json` | responses that hit the token limit dropped (robustness appendix) |
| `python bench/pool.py` | `results/pool.json` | random-effects pooling, HKSJ intervals |
| `python bench/robust_stats.py` | `results/robust_stats.json` | base-vs-base null calibration; joint bootstrap across pairs |
| `python bench/recipe2.py` | `results/recipe2.json` | ORZ and Oat-Zero, with answer-format variants (figures) |
| `python bench/selftrain.py <tags>` | `results/selftrain.json` | controlled runs R0–R3 against the base |
| `python bench/selftrain_curves.py` | `results/selftrain_curves.json` | training curves |
| `python bench/gain_gap2.py` | `results/gain_gap_split.json` | gain gap with split-half matching |
| `python bench/fresh.py` | `results/fresh.json` | fresh problems vs MATH-P-Simple |
| `python bench/fresh_controls.py` | `results/fresh_controls.json` | modal control and difficulty strata on fresh problems |
| `python bench/gain_gap_fresh.py` | `results/gain_gap_fresh.json` | gain gap on fresh problems |
| `python bench/familiarity_dose.py` | `results/familiarity_dose.json` | Min-K% terciles within MATH-Perturb |
| `python bench/freq_regression.py all` | `results/freq_regression.json` | frequency-matched regression: pairs, null calibration, contrasts with R2, leave-one-recipe-out |
| `python bench/selection_notmpl.py` | `results/selection_notmpl.json` | Qwen2.5-Math-7B prompted with the bare question: ratios and sibling/modal excesses |
| `python bench/gain_gap_notmpl.py` | `results/gain_gap_notmpl.json` | the same base: gain gaps |
| `python bench/freqreg_notmpl.py` | `results/freqreg_notmpl.json` | the same base: frequency-matched regression |
| `python bench/orz_tag.py` | `results/orz_tag.json` | ORZ base read from its `<answer>` tags |
| `python bench/ext_overlap.py` | `data/rl_data_ext/overlap.json` | originals in the ORZ and Oat-Zero RL data (needs those public datasets, not included; sources in the script) |
| `python contam/c2_stats.py` | `results/c2.json` | familiarity injection, difference-in-differences |
| `python bench/gsm_boundary.py` | `results/gsm_regurg.json` | GSM-Symbolic boundary check |
| `python bench/trace.py` | stdout | edit-token use in responses (probes section) |
| `python bench/prior_analysis.py` | `results/gcp/prior/prior_summary.json` | answer-prior probe |
| `python bench/trunc_analysis.py` | `results/gcp/trunc/trunc_outcomes.json` | truncation probe |
| `python paper/latex/make_tables.py` | `paper/latex/sections/tab_*.tex` | every table in the paper |
| `python paper/make_figures.py` | `paper/figures/` | every figure in the paper |

`<tags>` for `selftrain.py` are the sample files whose names start with `st_`, `t1_r` or `t1_public`.

**Graded samples.** Each line of `results/samples/<run>.jsonl` is one sampled response. Fields:

- `set`, `id`, `sample`: which problem and which of the 16 samples.
- `pred_srl`, `correct_srl`: the answer read with SimpleRL-Zoo's extraction protocol, and whether it is correct.
- `pred`, `correct`: the same under the strict protocol.
- `orig_answer_hit_srl`: whether a perturbed-problem response gives the original problem's answer.
- `pred_tag`: the answer inside the last `<answer>` tag, which is ORZ's own format.
- `n_tokens`, `truncated`: response length, and whether it hit the token limit.

To keep the package small, the response text is kept only for the perturbed-problem responses of the five pairs the probes use (`s1_*`, `s2_*_all`, `t1_base`, `t1_public_rl`) and of the ORZ pair (`s3_orz_*`, for `bench/orz_tag.py`). The other response texts (about 3 GB) are not included; no analysis above needs them.

## 2. Generation

**Evaluation sets.**
- `bench/build_eval_sets.py` builds `data/eval_sets.jsonl`.
  - MATH-Perturb simple and hard come from github.com/Kaffaljidhmah2/MATH-Perturb (Apache 2.0).
  - Their 278 MATH originals are recovered by fuzzy matching.
- `data/eval_sets_fresh.jsonl` holds the fresh problems. They are also released separately in `../data/`.

**Sampling.** We draw 16 samples per problem at temperature 0.6, top-p 0.95, with a 3,072-token limit.
- `gcp/gen.py` samples with vLLM on one GPU. Each run's config is in `gcp/configs/*.json` and gives the models, prompt template and sets. For example, `s1_*` covers the SimpleRL pairs and `eval-*` the controlled-training checkpoints.
- `kaggle/run_vllm.py` holds the shared prompt templates.
- `bench/sample.py` is the MLX equivalent.
- `bench/grade_raw.py` grades raw output with `bench/grader.py`.
- `gs://BUCKET/...` in a config stands for one of our own checkpoints, stored in a cloud bucket.

**Contamination and familiarity.**
- `contam/prefix_completion.py` (MLX) and `gcp/prefix.py` (vLLM, for 14B–32B) run the prefix-completion audit; `contam/run_orig.sh` is the sweep. Output goes to `results/prefix/`.
- `bench/familiarity.py <model> <name>` computes Min-K% and Min-K%++ with MLX and writes `results/familiarity/`.

**Probes.** These run on a GPU.
- `gcp/prior.py` is the answer-prior probe, writing `results/gcp/prior/`.
- `gcp/truncate.py` is the truncation probe, writing `results/gcp/trunc/`. It reads each model's own sampled responses.

**Controlled GRPO training (R0–R3).**
- `gcp/train/prepare_data.py` builds the R0, R1 and random-reward training sets from SimpleRL-Zoo's MATH level 3–5 data.
  - R1 removes the problems listed in `data/simplerl/overlap.json`, which comes from `bench/train_overlap.py`.
- `gcp/train/train_grpo.sh <config.env> <checkout> <data> <out>` runs verl's GRPO with the per-run settings in `gcp/train/configs/`.
  - It uses SimpleRL-Zoo (github.com/hkust-nlp/simpleRL-reason, commit `cf1c7858bfc145a27aa733e75d930d34f0d318a6`), patched by `gcp/train/patch_repo.py`.
- The patch makes three changes:
  1. Data source `simplelr_random` gets a fair-coin reward (R2).
  2. Answers longer than 300 characters are scored wrong without being parsed.
  3. Each reward worker's memory is capped.
- Changes 2 and 3 were added on 2026-10-16 and 2026-10-18, after pathological answers exhausted host memory. Runs started before those dates ran without them.

**Familiarity injection (C2).**
- `contam/c2_prep.py split|solve|build|check` does the following:
  - splits the fresh problems into halves (`data/c2/split.json`);
  - samples the base model's own solutions (`data/c2/solutions_self.jsonl`);
  - builds the continued-pretraining documents for half A (`data/c2/cpt_A_self/`);
  - checks the injected model.
- `bash contam/c2_run.sh 2 _self` runs full-parameter continued pretraining with MLX (`data/c2/cpt.yaml`). The resulting model is then trained with the R0 recipe (`gcp/train/configs/c2_s*.env`).
