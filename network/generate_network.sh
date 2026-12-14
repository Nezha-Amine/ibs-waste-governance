#!/usr/bin/env bash
# =============================================================================
# generate_network.sh - One-time setup for the IBS Besu QBFT consortium network
# =============================================================================
#
# WHAT THIS SCRIPT DOES (high level):
#   1. Uses Besu's built-in "operator generate-blockchain-config" tool to create:
# - genesis.json  (the shared chain definition, including QBFT validator list)
# - 4 node key pairs (private keys used for P2P identity and QBFT signing)
#   2. Copies those artifacts into named node folders for our 4 stakeholders:
#        bootnode, manufacturer, recycler, regulator
#   3. Computes the bootnode "enode URL" so other nodes know how to find it on
#      the Docker network.
#
# WHEN TO RUN:
#   Run once before the first "docker compose up", or whenever you want to
#   regenerate keys/genesis from scratch (this wipes existing node data).
#
# REQUIREMENTS:
# - Docker (the script runs Besu inside a container; no local Java install needed)
# - bash
#
# =============================================================================

set -euo pipefail

# --- Git Bash on Windows: stop MSYS from rewriting Docker container paths -------
# Git Bash converts "/config" into "C:/Program Files/Git/config", which breaks
# "docker run -w /config". MSYS_NO_PATHCONV disables that behaviour.
if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null)" == MINGW* ]]; then
  export MSYS_NO_PATHCONV=1
  export MSYS2_ARG_CONV_EXCL='*'
fi

# --- Configuration (pinned versions and paths) --------------------------------
BESU_VERSION="26.6.0"
BESU_IMAGE="hyperledger/besu:${BESU_VERSION}"
CHAIN_ID="1337"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Docker Desktop on Windows bind mounts work best with a Windows-style host path.
if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null)" == MINGW* ]]; then
  if SCRIPT_DIR_WIN="$(cd "${SCRIPT_DIR}" && pwd -W 2>/dev/null)"; then
    DOCKER_MOUNT_DIR="${SCRIPT_DIR_WIN//\\//}"
  else
    DOCKER_MOUNT_DIR="${SCRIPT_DIR}"
  fi
else
  DOCKER_MOUNT_DIR="${SCRIPT_DIR}"
fi
cd "${SCRIPT_DIR}"

# Stakeholder node names in the order we assign generated keys.
# All four are QBFT validators; bootnode also acts as the P2P discovery entry point.
NODE_NAMES=(bootnode manufacturer recycler regulator)

GENERATED_DIR="${SCRIPT_DIR}/networkFiles"
NODES_DIR="${SCRIPT_DIR}/nodes"

echo "=== IBS Besu QBFT network generator ==="
echo "Besu image : ${BESU_IMAGE}"
echo "Chain ID   : ${CHAIN_ID}"
echo ""

# --- Step 0: Stop running containers before wiping data ------------------------
# If containers are still up, they keep the old blockchain DB in memory even
# after we delete nodes/*/data on disk. Always stop the network first.
echo "[0/5] Stopping any running network containers..."
if docker ps -a --format '{{.Names}}' | grep -qE '^ibs-(bootnode|manufacturer|recycler|regulator)$'; then
  # Use a relative .env path (we are already in SCRIPT_DIR). Git Bash turns
  # absolute paths like /c/Users/... into invalid C:\c\Users\... for docker compose.
  if [[ -f .env ]]; then
    docker compose --env-file .env down
  else
    docker stop ibs-bootnode ibs-manufacturer ibs-recycler ibs-regulator 2>/dev/null || true
    docker rm ibs-bootnode ibs-manufacturer ibs-recycler ibs-regulator 2>/dev/null || true
    docker network rm ibs-besu-qbft_besu-net 2>/dev/null || true
  fi
  echo "  Containers stopped."
else
  echo "  No running containers found."
fi

# --- Step 1: Clean previous generated artifacts ------------------------------
# Node "data/" directories hold the blockchain database; remove them so a fresh
# genesis produces a clean chain. Keys are regenerated too.
echo "[1/5] Removing previous generated files (if any)..."
rm -rf "${GENERATED_DIR}" "${NODES_DIR}" "${SCRIPT_DIR}/genesis.json" "${SCRIPT_DIR}/.env"

# --- Step 2: Generate genesis + keys with Besu's operator tool ---------------
# "generate-blockchain-config" reads qbftConfigFile.json and writes:
#   networkFiles/genesis.json
#   networkFiles/keys/<validator-address>/key   (and key.pub)
# The extraData field in genesis.json (validator addresses) is filled in automatically.
echo "[2/5] Running Besu operator generate-blockchain-config..."
# Run as root inside the container so file permissions work on both Linux and Windows mounts.
# Note: Besu may exit non-zero on Windows Docker even when files are written successfully,
# so we verify genesis.json exists rather than relying on the exit code alone.
docker run --rm \
  -v "${DOCKER_MOUNT_DIR}:/config" \
  "${BESU_IMAGE}" \
  operator generate-blockchain-config \
    --config-file=/config/qbftConfigFile.json \
    --to=/config/networkFiles \
    --private-key-file-name=key \
  || true

if [[ ! -f "${GENERATED_DIR}/genesis.json" ]]; then
  echo "ERROR: Besu did not produce ${GENERATED_DIR}/genesis.json" >&2
  exit 1
fi

# --- Step 3: Copy genesis to the network root ---------------------------------
echo "[3/5] Installing genesis.json..."
cp "${GENERATED_DIR}/genesis.json" "${SCRIPT_DIR}/genesis.json"

# Verify chain ID matches our documented value.
GENESIS_CHAIN_ID=$(grep -o '"chainId"[[:space:]]*:[[:space:]]*[0-9]*' "${SCRIPT_DIR}/genesis.json" | grep -o '[0-9]*$')
if [[ "${GENESIS_CHAIN_ID}" != "${CHAIN_ID}" ]]; then
  echo "ERROR: genesis chainId is ${GENESIS_CHAIN_ID}, expected ${CHAIN_ID}" >&2
  exit 1
fi

# --- Step 4: Assign generated keys to named stakeholder folders --------------
# Besu names key directories by the node's Ethereum address (derived from the key).
# We map them in sorted order to our human-readable stakeholder names.
echo "[4/5] Assigning keys to stakeholder node directories..."
mkdir -p "${NODES_DIR}"

mapfile -t KEY_DIRS < <(find "${GENERATED_DIR}/keys" -mindepth 1 -maxdepth 1 -type d | sort)
if [[ "${#KEY_DIRS[@]}" -ne 4 ]]; then
  echo "ERROR: expected 4 generated key directories, found ${#KEY_DIRS[@]}" >&2
  exit 1
fi

for i in "${!NODE_NAMES[@]}"; do
  NODE="${NODE_NAMES[$i]}"
  SRC="${KEY_DIRS[$i]}"
  DEST="${NODES_DIR}/${NODE}"

  mkdir -p "${DEST}/data"
  cp "${SRC}/key" "${DEST}/key"
  if [[ -f "${SRC}/key.pub" ]]; then
    cp "${SRC}/key.pub" "${DEST}/key.pub"
  fi

  echo "  -> ${NODE}  (address dir: $(basename "${SRC}"))"
done

# --- Step 5: Build bootnode enode URL for Docker Compose ----------------------
# Other nodes connect to the bootnode using its enode URL:
#   enode://<128-char-public-key>@bootnode:30303
# "bootnode" is the Docker Compose service name (DNS name on the internal network).
echo "[5/5] Computing bootnode enode URL..."

# Read the bootnode public key from key.pub (written by generate-blockchain-config).
# Enode node IDs are 128 hex characters (uncompressed secp256k1 public key, no 0x04 prefix).
PUBKEY=$(tr -d '\n\r' < "${NODES_DIR}/bootnode/key.pub")
PUBKEY="${PUBKEY#0x}"
PUBKEY="${PUBKEY#04}"

# Static IP for bootnode on the Docker bridge network (Besu enode URLs require an IP, not a hostname).
BOOTNODE_IP="172.28.0.2"

BOOTNODE_ENODE="enode://${PUBKEY}@${BOOTNODE_IP}:30303"

cat > "${SCRIPT_DIR}/.env" <<EOF
# Written by generate_network.sh - do not edit by hand.
# Used by docker-compose.yml for --bootnodes on follower nodes.
BESU_VERSION=${BESU_VERSION}
CHAIN_ID=${CHAIN_ID}
BOOTNODE_IP=${BOOTNODE_IP}
BOOTNODE_ENODE=${BOOTNODE_ENODE}
EOF

echo ""
echo "=== Generation complete ==="
echo "  genesis.json     -> ${SCRIPT_DIR}/genesis.json"
echo "  node keys/data     -> ${NODES_DIR}/<node>/"
echo "  bootnode enode     -> ${BOOTNODE_ENODE}"
echo ""
echo "Next step: ./start_network.sh"
echo ""
echo "Note: start_network.sh will recreate all containers so they load the new genesis."
