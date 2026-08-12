#!/usr/bin/env bash
# Start the rollout server before running this script: bash rollout_serve.sh
#
# By default, training connects to one MuseCritic service on port 8002 and one
# MuCodec service on port 8003.
set -euo pipefail

PLUGIN="/path/to/MuseCritic/muse_grpo/plugin.py"
DATASET="/path/to/MuseCritic/muse_grpo/grpo_train.jsonl"
OUTPUT_DIR="/path/to/MuseCritic/muse_grpo/output"
LOG_DIR="/path/to/MuseCritic/muse_grpo/logs"
TRAIN_LOG="/path/to/MuseCritic/muse_grpo/logs/train.log"
mkdir -p "${LOG_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
export NPROC_PER_NODE=6
export MODEL="${MODEL:-/path/to/Muse-0.6B}"
export VLLM_SERVER_HOST="${VLLM_SERVER_HOST:-127.0.0.1}"
export VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-8001}"
export MUSE_CRITIC_API_BASE="${MUSE_CRITIC_API_BASE:-http://127.0.0.1:8002/v1}"
export MUSE_MUCODEC_API_BASE="${MUSE_MUCODEC_API_BASE:-http://127.0.0.1:8003}"
export MUSE_MUCODEC_MAX_WORKERS="${MUSE_MUCODEC_MAX_WORKERS:-1}"
export MUSE_CRITIC_MAX_WORKERS="${MUSE_CRITIC_MAX_WORKERS:-1}"
export MUSE_CRITIC_MAX_BATCH_SIZE="${MUSE_CRITIC_MAX_BATCH_SIZE:-1}"
export MUSE_CRITIC_MAX_NEW_TOKENS="${MUSE_CRITIC_MAX_NEW_TOKENS:-4096}"

swift rlhf \
    --rlhf_type grpo \
    --model_type qwen3 \
    --model "${MODEL}" \
    --reward_funcs musecritic_rm \
    --external_plugins "${PLUGIN}" \
    --tuner_type full \
    --dataset "${DATASET}" \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host "${VLLM_SERVER_HOST}" \
    --vllm_server_port "${VLLM_SERVER_PORT}" \
    --vllm_server_pass_dataset true \
    --vllm_server_timeout 240 \
    --max_completion_length 3000 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --num_generations 8 \
    --learning_rate 1e-6 \
    --save_steps 20 \
    --save_total_limit 16 \
    --logging_steps 1 \
    --max_length 20000 \
    --output_dir "${OUTPUT_DIR}" \
    --warmup_ratio 0.05 \
    --dataset_num_proc 8 \
    --temperature 0.9 \
    --repetition_penalty 1.3 \
    --top_p 0.9 \
    --deepspeed zero3 \
    --report_to tensorboard \
    --log_completions true \
    --logging_dir "${OUTPUT_DIR}" \
    2>&1 | tee "${TRAIN_LOG}"
