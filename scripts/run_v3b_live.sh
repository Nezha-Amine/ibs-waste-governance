#!/usr/bin/env bash
# run_v3b_live.sh - steps 3 to 5 of run_v3b.sh (steps 1 and 2 already finished).
# From the repository root in Git Bash, venv active, 4 Besu nodes running:   bash scripts/run_v3b_live.sh
set -e
SAMPLE="${SAMPLE:-${IBS_SAMPLE:-stage_b/outputs/live_sample}}"
echo "== 3/5 live run: operator + blind third signer, labels altered to match the registry, NO operator exclusion"
python scripts/live_loop_v3.py --blind-third --tamper-match --tamper 4 --sample "$SAMPLE"
echo "== 4/5 live run: same attack WITH operator exclusion"
python scripts/live_loop_v3.py --blind-third --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "== 5/5 live run: every signer recomputes, same attack, operator exclusion"
python scripts/live_loop_v3.py --all-verify --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "DONE"
