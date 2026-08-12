#!/usr/bin/env bash
# Single-GPU MuCodec audio decoding service. Default endpoint: http://127.0.0.1:8003
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUCODEC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GPU_ID="${MUSE_MUCODEC_GPU_ID:-0}"
DEVICE="${MUSE_MUCODEC_DEVICE:-cuda:0}"
CKPT_PATH="${MUSE_MUCODEC_CKPT:-${MUCODEC_ROOT}/ckpt/mucodec.pt}"
HOST="${MUSE_MUCODEC_API_HOST:-0.0.0.0}"
PORT="${MUSE_MUCODEC_API_PORT:-8003}"

echo "[MuCodec] checkpoint=${CKPT_PATH}"
echo "[MuCodec] gpu=${GPU_ID} endpoint=http://${HOST}:${PORT}"

cd "${MUCODEC_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python "${SCRIPT_DIR}/mucodec_serve.py" \
    --model "${CKPT_PATH}" \
    --device "${DEVICE}" \
    --host "${HOST}" \
    --port "${PORT}"
