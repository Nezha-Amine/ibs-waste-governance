#!/usr/bin/env bash
# run_v3b_live2.sh - reruns live steps 4 and 5 with the read-back fix (about 10 minutes).
set -e
SAMPLE="${SAMPLE:-${IBS_SAMPLE:-stage_b/outputs/live_sample}}"
echo "== 4/5 live run: blind third signer, match-to-registry tampering, operator exclusion"
python scripts/live_loop_v3.py --blind-third --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "== 5/5 live run: every signer recomputes, same attack, operator exclusion"
python scripts/live_loop_v3.py --all-verify --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "DONE"
