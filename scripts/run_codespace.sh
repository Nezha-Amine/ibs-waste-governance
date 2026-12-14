#!/usr/bin/env bash
# run_codespace.sh - network-delay experiment for the IBS Besu network on a Linux machine (GitHub Codespaces).
# Usage (from the repository root):   bash scripts/run_codespace.sh
# Applies 0, 50, 100 and 200 ms one-way delay (+/-10% jitter) to every validator with Linux netem,
# measures the real round-trip time between validators, and runs the full lifecycle test at each level.
set -u
cd "$(dirname "$0")/.."
N=${N:-30}
OD=evidence/ledger; mkdir -p "$OD"
NODES="ibs-bootnode ibs-manufacturer ibs-recycler ibs-regulator"
source network/.env

echo "== 1. machine and tool checks"
{ echo "kernel: $(uname -r)"; echo "cpus: $(nproc)"; free -g | head -2; docker version --format 'docker {{.Server.Version}}'; } | tee "$OD/machine_info.txt" || { echo "STOP: Docker is not available"; exit 1; }
docker pull -q nicolaka/netshoot >/dev/null
if ! docker run --rm --cap-add NET_ADMIN nicolaka/netshoot sh -c 'tc qdisc add dev eth0 root netem delay 10ms && tc qdisc show dev eth0'; then
  echo "STOP: netem is NOT available on this machine. Capture this output for debugging."; exit 1; fi
echo "netem OK"

echo "== 2. Python packages"
python3 -m pip install -q web3==7.6.0 requests || { echo "STOP: pip install failed"; exit 1; }

echo "== 3. start a fresh 4-node Besu network"
mkdir -p network/nodes/{bootnode,manufacturer,recycler,regulator}/data
chmod -R 777 network/nodes
(cd network && docker compose --env-file .env up -d) || { echo "STOP: docker compose failed"; exit 1; }
for i in $(seq 1 60); do
  B=$(curl -s -X POST -H 'Content-Type: application/json' --data '{"jsonrpc":"2.0","method":"eth_blockNumber","params":[],"id":1}' http://127.0.0.1:8545 | python3 -c 'import sys,json;print(int(json.load(sys.stdin)["result"],16))' 2>/dev/null || echo 0)
  [ "$B" -ge 5 ] && break; sleep 5
done
echo "chain height: $B"; [ "$B" -ge 5 ] || { echo "STOP: network did not start producing blocks"; docker logs --tail 30 ibs-manufacturer; exit 1; }

netem() {  # $1 = add|del, $2 = delay ms ; fails loudly
  for c in $NODES; do
    if [ "$1" = "add" ]; then
      docker run --rm --net "container:$c" --cap-add NET_ADMIN nicolaka/netshoot \
        tc qdisc replace dev eth0 root netem delay "${2}ms" "$(( $2 / 10 ))ms" || { echo "STOP: could not add delay on $c"; exit 1; }
    else
      docker run --rm --net "container:$c" --cap-add NET_ADMIN nicolaka/netshoot tc qdisc del dev eth0 root >/dev/null 2>&1 || true
    fi
  done
}
rtt() { docker run --rm --net container:ibs-manufacturer nicolaka/netshoot ping -c 20 -q "$BOOTNODE_IP" | tail -1; }
trap 'echo "removing delay"; netem del 0' EXIT

for D in 0 50 100 200; do
  netem del 0
  if [ "$D" -gt 0 ]; then netem add "$D"; sleep 20; fi
  echo "== delay ${D} ms one-way on every validator"
  docker run --rm --net container:ibs-manufacturer nicolaka/netshoot tc qdisc show dev eth0 | tee "$OD/qdisc_delay${D}.txt"
  R=$(rtt); echo "measured RTT manufacturer->bootnode: $R" | tee "$OD/rtt_delay${D}.txt"
  python3 scripts/lifecycle_wan.py --n "$N" --label "delay${D}" || echo "run at ${D} ms failed"
done
netem del 0
(cd network && docker compose --env-file .env down)
python3 -c "import shutil;shutil.make_archive('wan_results','zip','evidence/ledger')"
echo "DONE. Download wan_results.zip (right-click it in the Explorer panel, Download) and store it under evidence/ledger/"
