#!/usr/bin/env bash
# run_v3b.sh - third review: V3 with operator exclusion; "alter to match the registry" attack.
# From the repository root in Git Bash, venv active, 4 Besu nodes running:   bash scripts/run_v3b.sh
# About 30 minutes. Results go to evidence/integration/.
set -e
SAMPLE="${SAMPLE:-${IBS_SAMPLE:-stage_b/outputs/live_sample}}"
echo "== 1/5 benchmark + fault injection (V3 with operator exclusion), n = 30"
python scripts/v3_bench_faults.py --backend besu --n 30
echo "== 2/5 registry-binding run (200 components)"
python scripts/registry_binding_v3.py --n 200 --subst 0.2
echo "== 3/5 live run: operator + blind third signer, labels altered to match the registry, NO operator exclusion"
python scripts/live_loop_v3.py --blind-third --tamper-match --tamper 4 --sample "$SAMPLE"
echo "== 4/5 live run: same attack WITH operator exclusion"
python scripts/live_loop_v3.py --blind-third --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "== 5/5 live run: every signer recomputes, same attack, operator exclusion"
python scripts/live_loop_v3.py --all-verify --tamper-match --tamper 4 --exclude-operator --sample "$SAMPLE"
echo "DONE"
