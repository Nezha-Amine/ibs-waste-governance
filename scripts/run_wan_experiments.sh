#!/usr/bin/env bash
# run_wan_experiments.sh - lifecycle test under 0, 50 and 100 ms of added delay between validators.
# Run from the repository root in Git Bash, with the Besu network running and the .venv active.
# Delay is added with Linux netem from a helper container (nicolaka/netshoot) that joins each
# Besu container's network namespace. The delay is removed at the end (and on Ctrl+C).
set -u
NODES="ibs-bootnode ibs-manufacturer ibs-recycler ibs-regulator"
N=${N:-30}
export MSYS_NO_PATHCONV=1

netem() {  # $1 = add|del, $2 = delay ms
  for c in $NODES; do
    if [ "$1" = "add" ]; then
      docker run --rm --net "container:$c" --cap-add NET_ADMIN nicolaka/netshoot \
        tc qdisc replace dev eth0 root netem delay "${2}ms" "$(( $2 / 10 ))ms" >/dev/null
    else
      docker run --rm --net "container:$c" --cap-add NET_ADMIN nicolaka/netshoot \
        tc qdisc del dev eth0 root >/dev/null 2>&1 || true
    fi
  done
}
trap 'echo "removing delay"; netem del 0' EXIT

docker pull -q nicolaka/netshoot >/dev/null
for D in 0 50 100; do
  netem del 0
  if [ "$D" -gt 0 ]; then netem add "$D"; echo "== added ${D} ms (+/- $((D/10)) ms) delay on all validators"; sleep 20; fi
  python scripts/lifecycle_wan.py --n "$N" --label "delay${D}" || echo "run at ${D} ms failed"
done
echo "done. results in evidence/ledger/lifecycle_delay*.json"
