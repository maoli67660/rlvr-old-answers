#!/bin/bash
# C2 local pipeline after `c2_prep.py solve`: base check, build CPT data, full CPT on half A, fuse, check.
#   bash contam/c2_run.sh REPS [SUFFIX]   (REPS = repetitions of each injected problem; iters = 130*REPS/8)
set -e
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
R=${1:-8}
SUF=${2:-}   # "" = Qwen-Math-7B solutions, "_self" = the base model's own solutions
TAG=c2_cptA${SUF}_r$R
[ -f results/c2/c2_base_check.json ] || $PY contam/c2_prep.py check --model Qwen/Qwen2.5-1.5B --tag c2_base
$PY contam/c2_prep.py build --half A --reps $R --suffix "$SUF"
IT=$((130 * R / 8))
sed "s/\[1.0e-5, 130, 1.0e-6\]/[1.0e-5, $IT, 1.0e-6]/" data/c2/cpt.yaml > data/c2/cpt_$TAG.yaml
mkdir -p models/$TAG
$PY -m mlx_lm lora -c data/c2/cpt_$TAG.yaml --model Qwen/Qwen2.5-1.5B --train --data data/c2/cpt_A$SUF \
    --iters $IT --adapter-path models/$TAG/adapter
$PY -m mlx_lm fuse --model Qwen/Qwen2.5-1.5B --adapter-path models/$TAG/adapter --save-path models/$TAG/hf || [ -f models/$TAG/hf/model.safetensors ]  # model-card step needs the hub; weights are saved before it
rm -rf models/$TAG/adapter
$PY contam/c2_prep.py check --model models/$TAG/hf --tag $TAG
echo DONE $TAG
