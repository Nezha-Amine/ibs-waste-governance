#!/usr/bin/env bash
# run_v3.sh - Dec 2026 revision, second review: V3 contract runs on the Besu network.
# From the repository root in Git Bash, with the venv active and the four Besu nodes running:
#     bash run_v3.sh
# Takes about 25 minutes. Results go to evidence/integration/.
set -e
SAMPLE="${SAMPLE:-${IBS_SAMPLE:-stage_b/outputs/live_sample}}"
echo "== 1/4 benchmark + extended fault injection (V3 vs V2, n = 30 per operation, as in evidence/ledger/bench_faults_v3_besu.json)"
python scripts/v3_bench_faults.py --backend besu --n 30
echo "== 2/4 registry-binding run (200 components, V3, published Stage C rules)"
python scripts/registry_binding_v3.py --n 200 --subst 0.2
echo "== 3/4 integrated live run, every signer recomputes"
python scripts/live_loop_v3.py --all-verify --sample "$SAMPLE"
echo "== 4/4 integrated live run, negative control (one blind signer)"
python scripts/live_loop_v3.py --blind-third --sample "$SAMPLE"
echo "DONE. Results are under evidence/integration/ (filenames containing v3)."
