#!/usr/bin/env bash
# run_v3c.sh - four-signer configuration on the Besu network (about 25 minutes).
# Start the network first (network/start_network.sh), then run from the repository root.
set -e
SAMPLE="${SAMPLE:-${IBS_SAMPLE:-stage_b/outputs/live_sample}}"
echo "== 1/3 four-signer cases: absence, collusion, revocation without replacement, pair hash (A25)"
python scripts/v3_n4_cases.py --backend besu
echo "== 2/3 live run L6: four signers, operator excluded, one blind signer, pair hash"
python scripts/live_loop_v3.py --n4 --blind-third --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "== 3/3 live run L7: four signers, regulator signer offline, others recompute"
python scripts/live_loop_v3.py --n4 --all-verify --absent regulator --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "DONE - outputs in evidence/integration/ (v3_n4_cases_besu.json, live_loop_v3_*_n4*.json)"
