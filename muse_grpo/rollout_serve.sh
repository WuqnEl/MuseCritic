#!/usr/bin/env bash
# Start this rollout server before running train.sh for GRPO training.
#
# Generation parameters match Muse/infer/batch_multi_generate.py:
#   max_tokens=3000, temperature=0.9, top_p=0.9, repetition_penalty=1.3
#   max_model_len=20000, gpu_memory_utilization=0.8, enforce_eager=True
set -euo pipefail

PLUGIN="/path/to/MuseCritic/muse_grpo/plugin.py"
MULTI_TURN_SCHEDULER="${MULTI_TURN_SCHEDULER:-muse_multi_turn_scheduler}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODEL="${MODEL:-/path/to/Muse-0.6B}"
export ROLLOUT_HOST="${ROLLOUT_HOST:-127.0.0.1}"
export ROLLOUT_PORT="${ROLLOUT_PORT:-8001}"

echo "[rollout_serve] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

swift rollout \
    --model_type qwen3 \
    --model "${MODEL}" \
    --external_plugins "${PLUGIN}" \
    --multi_turn_scheduler "${MULTI_TURN_SCHEDULER}" \
    --vllm_use_async_engine true \
    --host "${ROLLOUT_HOST}" \
    --port "${ROLLOUT_PORT}" \
    --vllm_max_model_len 20000 \
    --vllm_gpu_memory_utilization 0.7 \
    --temperature 0.9 \
    --repetition_penalty 1.3 \
    --top_p 0.9
