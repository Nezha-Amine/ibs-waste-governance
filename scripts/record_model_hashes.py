#!/usr/bin/env python3
"""
record_model_hashes.py - record the model files and model hashes behind the live runs L1 to L12.

Writes evidence/integration/approved_model_hashes.json with three parts:

  files       SHA-256 of the Stage C rule file (scripts/stage_c_disposition_v3.py, which the live
              scripts hash; stage_c/stage_c_disposition_v3.py is a byte-identical copy), the detector
              weights (models/best_v2.pt) and the Stage A model (models/xgboost_tuned.joblib).
  recorded    for each run L1 to L12, the model fields exactly as its evidence JSON records them
              (model_hashes, disposition_model_hash, rules, n_signers), copied without change, and
              whether each recorded SHA-256 equals the shipped file.
  derived     the bytes32 model ids that the live scripts approve in the GovernanceEngineV3
              constructor, computed from the shipped files with the formula in the scripts:
                scripts/live_loop_v3os.py lines 193, 194 and 206
                scripts/live_loop_v3.py   lines 115, 116 and 127
                k32 = Web3.keccak (scripts/v3_bench_faults.py line 39)
              stage_a  = k32(b"stage_a:" + sha256(xgboost_tuned.joblib))
              stage_b  = k32(b"stage_b:" + sha256(best_v2.pt))
              stage_c  = k32(b"stage_c:" + sha256(stage_c_disposition_v3.py))
              pair     = k32(abi_encode(["bytes32", "bytes32"], [stage_b, stage_c]))
              The approved ids are [stage_a, disposition], where disposition is the pair with --n4
              (four signers) and stage_c without it. The evidence JSONs do not record these ids;
              they are recomputed here.

Usage (from the repository root):
    python scripts/record_model_hashes.py [--root DIR] [--out PATH] [--force]
--root reads the release files from DIR (default: the repository that holds this script).
--out writes to PATH (default <root>/evidence/integration/approved_model_hashes.json). The script
refuses to overwrite an existing file unless --force is given.
Needs web3 and eth-abi (requirements-ledger.txt).
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

from eth_abi import encode as abi_encode
from web3 import Web3

RULE_FILE = "scripts/stage_c_disposition_v3.py"
RULE_COPY = "stage_c/stage_c_disposition_v3.py"
DETECTOR = "models/best_v2.pt"
STAGE_A = "models/xgboost_tuned.joblib"

RUNS = {
    "L1": "evidence/integration/live_loop_v3_allverify.json",
    "L2": "evidence/integration/live_loop_v3_blindthird.json",
    "L3": "evidence/integration/live_loop_v3_blindthird_match.json",
    "L4": "evidence/integration/live_loop_v3_blindthird_exop_match.json",
    "L5": "evidence/integration/live_loop_v3_allverify_exop_match.json",
    "L6": "evidence/integration/live_loop_v3_blindthird_exop_match_n4.json",
    "L7": "evidence/integration/live_loop_v3_allverify_exop_match_n4_absent-regulator.json",
    "L8": "evidence/integration/live_loop_v3os_L8.json",
    "L9": "evidence/integration/live_loop_v3os_L9.json",
    "L10": "evidence/integration/live_loop_v3os_L10.json",
    "L11": "evidence/integration/live_loop_v3os_L11.json",
    "L12": "evidence/integration/live_loop_v3os_L12.json",
}
RECORDED_FIELDS = ["rules", "model_hashes", "disposition_model_hash", "n_signers"]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def k32(x):
    return Web3.keccak(x)


def main():
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(here), help="repository folder to read (default: the one holding this script)")
    ap.add_argument("--out", default=None, help="output JSON path (default <root>/evidence/integration/approved_model_hashes.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out_path = Path(a.out) if a.out else root / "evidence" / "integration" / "approved_model_hashes.json"
    # refuse to replace an existing file unless --force is given
    if out_path.exists() and not a.force:
        sys.exit(f"ERROR: {out_path.resolve()} already exists; refusing to overwrite (use --force, or --out for a new path)")

    files = {name: sha256(root / name) for name in (RULE_FILE, RULE_COPY, DETECTOR, STAGE_A)}
    if files[RULE_FILE] != files[RULE_COPY]:
        print(f"WARNING: {RULE_FILE} and {RULE_COPY} differ")

    mhA = k32(b"stage_a:" + bytes.fromhex(files[STAGE_A]))
    mhB = k32(b"stage_b:" + bytes.fromhex(files[DETECTOR]))
    mhC = k32(b"stage_c:" + bytes.fromhex(files[RULE_FILE]))
    mhP = k32(abi_encode(["bytes32", "bytes32"], [mhB, mhC]))

    recorded = {}
    for run, rel in RUNS.items():
        d = json.loads((root / rel).read_text())
        rec = {"file": rel}
        for k in RECORDED_FIELDS:
            rec[k] = d[k] if k in d else "not recorded"
        mh = d.get("model_hashes", {})
        rec["recorded_stage_a_equals_shipped"] = mh.get("stage_a") == files[STAGE_A]
        rec["recorded_stage_b_equals_shipped"] = mh.get("stage_b") == files[DETECTOR]
        n4 = d.get("n_signers") == 4
        rec["approved_disposition_id_by_script"] = ("pair" if n4 else "stage_c") + (
            "" if "n_signers" in d else " (n_signers not recorded; the script uses stage_c without --n4)")
        recorded[run] = rec

    res = {
        "purpose": "Model files and model hashes behind the live runs L1 to L12 (Table 9).",
        "files_sha256": files,
        "rule_file_note": (f"The live scripts hash {RULE_FILE}; {RULE_COPY} is a byte-identical copy. "
                           "No evidence JSON records the rule-file SHA-256; the shipped file is the one the README "
                           "states was used, and the derived ids below assume it."),
        "derived_model_ids": {
            "formula_source": "scripts/live_loop_v3os.py lines 193, 194, 206; scripts/live_loop_v3.py lines 115, 116, 127; "
                              "k32 = Web3.keccak (scripts/v3_bench_faults.py line 39)",
            "stage_a": "0x" + mhA.hex().removeprefix("0x"),
            "stage_b": "0x" + mhB.hex().removeprefix("0x"),
            "stage_c": "0x" + mhC.hex().removeprefix("0x"),
            "pair_stage_b_stage_c": "0x" + mhP.hex().removeprefix("0x"),
            "approved_in_constructor": "[stage_a, disposition]; disposition = pair_stage_b_stage_c with --n4, stage_c without",
        },
        "recorded_per_run": recorded,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["derived_model_ids"], indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
