#!/usr/bin/env bash
# =============================================================================
# check_consensus.sh - Verify all 4 Besu nodes are synced and producing blocks
# =============================================================================
#
# HOW IT WORKS:
#   Each Besu node exposes a JSON-RPC HTTP API. We call eth_blockNumber on every
#   node to read the latest block height. In a healthy QBFT network:
# - All nodes should report the same (or nearly the same) block number
# - The number should increase over time (new blocks every ~2 seconds)
#
# We also call net_peerCount to confirm nodes are connected to peers.
#
# HOST RPC PORTS (see docker-compose.yml):
#   manufacturer  -> http://localhost:8545
#   regulator     -> http://localhost:8547
#   bootnode      -> http://localhost:8546
#   recycler      -> http://localhost:8548
#
# =============================================================================

set -euo pipefail

if [[ "${OS:-}" == "Windows_NT" || "$(uname -s 2>/dev/null)" == MINGW* ]]; then
  export MSYS_NO_PATHCONV=1
  export MSYS2_ARG_CONV_EXCL='*'
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Expected chain ID (1337 decimal = 0x539 hex)
EXPECTED_CHAIN_ID="0x539"

# JSON-RPC helper: POST a method and return the raw JSON response.
rpc_call() {
  local url="$1"
  local method="$2"
  local params="${3:-[]}"

  curl -sS -X POST "${url}" \
    -H "Content-Type: application/json" \
    -d "{\"jsonrpc\":\"2.0\",\"method\":\"${method}\",\"params\":${params},\"id\":1}"
}

hex_to_dec() {
  printf "%d" "$((16#${1#0x}))"
}

# Extract the "result" string field from a JSON-RPC response (simple grep/sed parsing).
json_result() {
  echo "$1" | grep -o '"result"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | grep -o '0x[0-9a-fA-F]*'
}

# Node list and host JSON-RPC URLs (parallel indexed arrays).
# We avoid bash associative arrays here because Git Bash on Windows can mangle
# URL values (notably bootnode's :8546) during MSYS path conversion, which
# caused the bootnode row to print as a stray number instead of a table line.
# 127.0.0.1 is used instead of "localhost" for the same reason.
NODE_NAMES=(bootnode manufacturer recycler regulator)
NODE_RPC=(
  "http://127.0.0.1:8546"
  "http://127.0.0.1:8545"
  "http://127.0.0.1:8548"
  "http://127.0.0.1:8547"
)

node_rpc_url() {
  local node="$1"
  local i
  for i in "${!NODE_NAMES[@]}"; do
    if [[ "${NODE_NAMES[$i]}" == "${node}" ]]; then
      # MSYS_NO_PATHCONV is already set above; quoting prevents re-conversion.
      echo "${NODE_RPC[$i]}"
      return 0
    fi
  done
  echo "ERROR: unknown node ${node}" >&2
  return 1
}

get_block_number() {
  local node="$1"
  local url response
  url=$(node_rpc_url "${node}")
  response=$(rpc_call "${url}" "eth_blockNumber")
  json_result "${response}"
}

get_peer_count() {
  local node="$1"
  local url response
  url=$(node_rpc_url "${node}")
  response=$(rpc_call "${url}" "net_peerCount")
  json_result "${response}"
}

echo "=== IBS Besu QBFT consensus check ==="
echo ""

# Verify containers are running
for c in ibs-bootnode ibs-manufacturer ibs-recycler ibs-regulator; do
  if ! docker ps --format '{{.Names}}' | grep -qx "${c}"; then
    echo "ERROR: container ${c} is not running. Start the network first." >&2
    exit 1
  fi
done

CHAIN_ID=$(json_result "$(rpc_call "http://localhost:8545" "eth_chainId")")
echo "Chain ID (manufacturer RPC): ${CHAIN_ID} (expected ${EXPECTED_CHAIN_ID})"
if [[ "${CHAIN_ID}" != "${EXPECTED_CHAIN_ID}" ]]; then
  echo "WARNING: chain ID mismatch" >&2
fi
echo ""

declare -A BLOCKS
declare -A PEERS

printf "%-14s %12s %8s %s\n" "NODE" "BLOCK" "PEERS" "RPC"
printf "%-14s %12s %8s %s\n" "----" "-----" "-----" "---"

for node in "${NODE_NAMES[@]}"; do
  rpc_url=$(node_rpc_url "${node}")
  block_hex=$(get_block_number "${node}")
  peer_hex=$(get_peer_count "${node}")

  if [[ -z "${block_hex}" ]]; then
    echo "ERROR: could not read block number from ${node} (${rpc_url})" >&2
    exit 1
  fi

  block_dec=$(hex_to_dec "${block_hex}")
  peer_dec=$(hex_to_dec "${peer_hex:-0x0}")

  BLOCKS["${node}"]="${block_dec}"
  PEERS["${node}"]="${peer_dec}"

  printf "%-14s %12d %8d %s\n" "${node}" "${block_dec}" "${peer_dec}" "${rpc_url}"
done

echo ""

# --- Consensus checks --------------------------------------------------------
# 1) All nodes should have at least one peer (connected to the network)
MIN_PEERS=1
for node in "${NODE_NAMES[@]}"; do
  if [[ "${PEERS[$node]}" -lt "${MIN_PEERS}" ]]; then
    echo "FAIL: ${node} has ${PEERS[$node]} peers (expected >= ${MIN_PEERS})" >&2
    exit 1
  fi
done

# 2) Block numbers should be within 1 of each other (allow one block propagation delay)
blocks=("${BLOCKS[bootnode]}" "${BLOCKS[manufacturer]}" "${BLOCKS[recycler]}" "${BLOCKS[regulator]}")
min_block=${blocks[0]}
max_block=${blocks[0]}
for b in "${blocks[@]}"; do
  (( b < min_block )) && min_block=$b
  (( b > max_block )) && max_block=$b
done

if (( max_block - min_block > 1 )); then
  echo "FAIL: block numbers diverged (min=${min_block}, max=${max_block})" >&2
  exit 1
fi

# 3) Chain should have progressed past genesis (block 0)
if (( max_block < 1 )); then
  echo "Waiting for blocks to be produced..."
  sleep 6
  max_block=$(hex_to_dec "$(get_block_number manufacturer)")
  if (( max_block < 1 )); then
    echo "FAIL: no blocks produced yet (still at block ${max_block})" >&2
    exit 1
  fi
fi

# 4) Verify blocks are still advancing
block_before="${max_block}"
sleep 4
block_after=$(hex_to_dec "$(get_block_number manufacturer)")

if (( block_after <= block_before )); then
  echo "FAIL: block height not advancing (${block_before} -> ${block_after})" >&2
  exit 1
fi

echo "PASS: All 4 nodes are connected, block heights agree (within 1 block),"
echo "      and the chain is advancing (${block_before} -> ${block_after})."
