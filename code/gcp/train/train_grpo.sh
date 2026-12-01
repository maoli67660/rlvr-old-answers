#!/usr/bin/env bash
# GRPO training for one controlled run (R0-R3, C2), as run on one A100 80GB.
# The verl command line is unchanged from our runs; cloud-specific code (checkpoint upload, preemption resume, VM
# self-deletion) is removed.
#
#   bash gcp/train/train_grpo.sh gcp/train/configs/r0_s1.env <SimpleRL-Zoo checkout, patched> <data dir> <out dir>
#
# Setup:
#   - SimpleRL-Zoo is github.com/hkust-nlp/simpleRL-reason at commit cf1c7858bfc145a27aa733e75d930d34f0d318a6.
#     Patch it with `python gcp/train/patch_repo.py <checkout>`.
#   - Install its environment: python 3.10, torch 2.4.0, vllm 0.6.3, flash-attn 2.7.0.post2, then `pip install -e <checkout>`.
#   - Data dir: <condition>/{train,test}.parquet, from `python gcp/train/prepare_data.py`
#     (needs SimpleRL-Zoo's data/simplelr_abel_level3to5 in data/simplerl/).
#     CONDITION in each .env picks the set: r0 (R0, R3 and C2; R3 only raises KL_LOSS_COEF), r1 (R1), random (R2).
#   - For C2, set MODEL_PATH to the continued-pretrained model made by `bash contam/c2_run.sh 2 _self`.
set -euo pipefail
CFG=$1; REPO=$2; DATA=$3; CK=$4
set -a; source "$CFG"; set +a
COND=$CONDITION
M=${MODEL_PATH:-$MODEL}   # MODEL_PATH overrides MODEL, e.g. a local copy of the C2 model
mkdir -p "$CK"

export VLLM_ATTENTION_BACKEND=XFORMERS RAY_DEDUP_LOGS=1 TOKENIZERS_PARALLELISM=true
# verl's loop stops as soon as global_steps reaches total_training_steps, before running or saving that
# step, hence TOTAL_STEPS + 1 below.
cd "$REPO"
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=$DATA/$COND/train.parquet data.val_files=$DATA/$COND/test.parquet \
  data.train_batch_size=$TRAIN_BATCH_SIZE data.val_batch_size=500 +data.seed=$SEED \
  data.max_prompt_length=$MAX_PROMPT_LENGTH data.max_response_length=$MAX_RESPONSE_LENGTH \
  actor_rollout_ref.model.path=$M \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=$LEARNING_RATE \
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_MAX_TOKENS \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$LOGPROB_MAX_TOKENS \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$LOGPROB_MAX_TOKENS \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEF \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.grad_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=$TEMPERATURE \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTIL \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1000)) \
  actor_rollout_ref.rollout.micro_rollout_batch_size=1024 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE \
  actor_rollout_ref.ref.log_prob_micro_batch_size=$LOG_PROB_MICRO_BATCH_SIZE \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  algorithm.kl_ctrl.kl_coef=0.001 \
  trainer.critic_warmup=0 \
  "trainer.logger=[console]" \
  trainer.project_name=p9 trainer.experiment_name=$(basename "$CFG" .env) \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 \
  trainer.save_freq=$SAVE_FREQ trainer.test_freq=$TEST_FREQ \
  trainer.total_training_steps=$((TOTAL_STEPS + 1)) trainer.total_epochs=100 \
  trainer.resume_mode=auto trainer.remove_previous_ckpt=False \
  trainer.default_local_dir=$CK
