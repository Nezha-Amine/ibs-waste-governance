#!/usr/bin/env bash
# =============================================================================
# stop_network.sh - Stop and remove the IBS Besu network containers
# =============================================================================
#
# Stops all Docker Compose services and removes containers. Node blockchain
# data under nodes/*/data/ is preserved so the chain state survives restarts.
# To fully reset the chain, run generate_network.sh again (which wipes data).
#
# =============================================================================

set -euo pipefail

if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null)" == MINGW* ]]; then
  export MSYS_NO_PATHCONV=1
  export MSYS2_ARG_CONV_EXCL='*'
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "Stopping IBS Besu network..."
docker compose --env-file .env down

echo "Done. Containers removed; node data directories kept under nodes/*/data/"
