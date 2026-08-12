#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
MOSS_AUDIO_FINETUNE_SCRIPT="/path/to/MOSS-Audio/finetune/finetune.py"
MOSS_AUDIO_MODEL_DIR="/path/to/MOSS-Audio-8B-Instruct"
SFT_DATA_PATH="/path/to/MuseCritic/dataset/sft_train.jsonl"
SFT_OUTPUT_DIR="/path/to/MuseCritic/train/sft_output"
DEEPSPEED_CONFIG="/path/to/MuseCritic/train/zero3.json"
LOG_FILE="${TRAIN_LOG_FILE:-/path/to/MuseCritic/train/sft_train.log}"
mkdir -p "${SFT_OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[$(date -Is)] Log file: $LOG_FILE"

accelerate launch --num_processes 4 "${MOSS_AUDIO_FINETUNE_SCRIPT}" \
    --model_dir "${MOSS_AUDIO_MODEL_DIR}" \
    --data_path "${SFT_DATA_PATH}" \
    --output_dir "${SFT_OUTPUT_DIR}" \
    --bf16 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --report_to tensorboard \
    --num_train_epochs 5 \
    --learning_rate 5e-5 \
    --gradient_checkpointing True \
    --attn_implementation flash_attention_2 \
    --max_len 10000 \
    --save_strategy epoch \
    --logging_steps 1 \
    --save_total_limit 10 \
    --warmup_ratio 0.05 \
    --deepspeed "${DEEPSPEED_CONFIG}"
