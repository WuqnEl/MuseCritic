#!/usr/bin/env bash
# Single-GPU MuseCritic service. Default endpoint: http://127.0.0.1:8002/v1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${MUSE_CRITIC_MODEL_DIR:-}" ]]; then
    echo "Set MUSE_CRITIC_MODEL_DIR to the self-contained MuseCritic model directory." >&2
    exit 1
fi

GPU_ID="${MUSE_CRITIC_GPU_ID:-0}"
HOST="${MUSE_CRITIC_HOST:-0.0.0.0}"
PORT="${MUSE_CRITIC_PORT:-8002}"
MAX_NEW_TOKENS="${MUSE_CRITIC_MAX_NEW_TOKENS:-4096}"

echo "[MuseCritic] model=${MUSE_CRITIC_MODEL_DIR}"
echo "[MuseCritic] gpu=${GPU_ID} endpoint=http://${HOST}:${PORT}/v1"

CUDA_VISIBLE_DEVICES="${GPU_ID}" python "${SCRIPT_DIR}/musecritic_serve.py" \
    --model "${MUSE_CRITIC_MODEL_DIR}" \
    --device cuda:0 \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-new-tokens "${MAX_NEW_TOKENS}"
