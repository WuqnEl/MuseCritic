#!/usr/bin/env bash
# Launch one deployment service in the current Python environment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE="${1:-}"

case "${SERVICE}" in
    musecritic)
        exec bash "${SCRIPT_DIR}/musecritic/deploy.sh"
        ;;
    mucodec)
        exec bash "${SCRIPT_DIR}/mucodec/deploy/deploy.sh"
        ;;
    *)
        echo "Usage: bash grpo_deploy.sh {musecritic|mucodec}" >&2
        echo "Run the two services in their corresponding Python environments." >&2
        exit 2
        ;;
esac
