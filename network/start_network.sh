#!/usr/bin/env bash
# =============================================================================
# start_network.sh - Start the 4-node IBS Besu QBFT network
# =============================================================================
#
# Uses Docker Compose to bring up all consortium nodes in detached mode.
# On first run, ensure you have already executed ./generate_network.sh.
#
# =============================================================================

set -euo pipefail

# Git Bash on Windows - avoid MSYS path mangling for Docker commands.
if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null)" == MINGW* ]]; then
  export MSYS_NO_PATHCONV=1
  export MSYS2_ARG_CONV_EXCL='*'
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ ! -f "${SCRIPT_DIR}/genesis.json" ]]; then
  echo "ERROR: genesis.json not found. Run ./generate_network.sh first." >&2
  exit 1
fi

if [[ ! -f "${SCRIPT_DIR}/nodes/bootnode/key" ]]; then
  echo "ERROR: node keys not found. Run ./generate_network.sh first." >&2
  exit 1
fi

echo "Pulling Besu image (if needed) and starting containers..."
# --force-recreate ensures every node reloads genesis/keys after regenerate_network.sh
docker compose --env-file .env up -d --force-recreate

echo ""
echo "Network is starting. Wait ~30 seconds for QBFT to begin producing blocks,"
echo "then run: ./check_consensus.sh"
