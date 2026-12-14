#!/usr/bin/env python3
"""
test_integration.py - End-to-end closed loop: real Stage A model + calibrated Stage B AP.

Flow for one component:
    Register -> Stage A XGBoost -> Stage B calibrated test AP -> Stage C rules -> on-chain

Stage B deliberately uses measured test-set AP (Table 4), NOT live YOLO inference.
This tests AI-to-governance coupling; the detector was evaluated separately.

PREREQUISITES:
 - Besu network running (network/start_network.sh)
 - Registry + governance deployed
 - Stage A model at models/xgboost_tuned.joblib

USAGE (from the repository root):
    python scripts/test_integration.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from eth_account import Account
from web3 import Web3
from web3.exceptions import ContractLogicError
from web3.middleware import ExtraDataToPOAMiddleware

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from integration_layer import (  # noqa: E402
    stage_a_probability,
    stage_a_verdict,
    stage_b_verdict,
    stage_c_verdict,
    submit_verdicts_onchain,
)
from load_models import (  # noqa: E402
    STAGE_A_DATASET_PATH,
    STAGE_A_ENCODERS_PATH,
    STAGE_A_MODEL_PATH,
    artifact_report,
    lookup_measured_ap,
    normalise_stage_b_material,
)

POC_ROOT = SCRIPT_DIR.parent
REGISTRY_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"
OUTPUT_PATH = POC_ROOT / "outputs" / "integration_run.json"

MANUFACTURER_RPC = "http://127.0.0.1:8545"
MANUFACTURER_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"

TARGET = "high_waste_flag"
TEST_COMPONENT_ID = "IBS-INTEG-2026-001"

# Physical condition for demo - kept below 0.65 so the documented Stage B
# contamination rule (low calibrated confidence AND poor condition) can fire
# for low-AP materials like plastic while still feeding Stage C.
DEMO_CONDITION_SCORE = 0.60


def _load_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    return key if key.startswith("0x") else f"0x{key}"


def _connect() -> Web3:
    w3 = Web3(Web3.HTTPProvider(MANUFACTURER_RPC))
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    if not w3.is_connected():
        print(f"ERROR: Besu not reachable at {MANUFACTURER_RPC}", file=sys.stderr)
        print("Start the network first: cd network && ./start_network.sh", file=sys.stderr)
        sys.exit(1)
    return w3


def _pick_demo_row() -> pd.Series:
    """
    Pick a high-waste dataset row whose material maps to Stage B 'plastic'
    (low measured AP ~0.496) so calibrated confidence drives MANUAL_REVIEW.
    """
    df = pd.read_csv(STAGE_A_DATASET_PATH)
    preferred = df[
        (df["material"] == "Mixed (Steel/Copper/PVC)") & (df[TARGET] == 1)
    ]
    pool = preferred if len(preferred) else df[df[TARGET] == 1]
    if pool.empty:
        raise RuntimeError("No high_waste_flag=1 rows in training dataset.")
    return pool.iloc[0]


def _row_to_features(row: pd.Series, feature_names: list[str]) -> dict:
    return {col: row[col] for col in feature_names}


def _ensure_component_registered(w3: Web3, registry, oracle: Account) -> None:
    try:
        existing = registry.functions.getComponent(TEST_COMPONENT_ID).call()
        if existing[8]:
            print(f"  Reusing registered component: {TEST_COMPONENT_ID}")
            return
    except ContractLogicError:
        pass

    from integration_layer import _send_tx

    receipt = _send_tx(
        w3,
        oracle,
        registry.functions.registerComponent(
            TEST_COMPONENT_ID,
            "AsiaPrecast Corp / Plant C",
            "Mixed Steel/Copper/PVC batch",
            "pipe_run",
            "Integration test slot M5b",
            "manufactured",
            oracle.address,
        ),
        label="registerComponent",
    )
    print(f"  Registered {TEST_COMPONENT_ID}  tx={receipt.transactionHash.hex()}")


def main() -> None:
    print("=" * 72)
    print("M5b Integration - Stage A model + calibrated Stage B AP -> on-chain")
    print("=" * 72)

    artifacts = artifact_report()
    print("\nStep 0 - located artifacts:")
    print(f"  Stage A model    : {artifacts['stage_a_model']}")
    print(f"  Stage A encoders : {artifacts['stage_a_encoders']}")
    print(f"  Training dataset : {artifacts['stage_a_dataset']}")
    print(f"  Stage B calibration: {artifacts['stage_b_calibration']}")

    if not artifacts["stage_a_model"]:
        print("\nERROR: Stage A model missing. Re-run model/m2_xgboost_shap.py.", file=sys.stderr)
        sys.exit(1)
    print()

    from load_models import load_stage_a_model

    demo_row = _pick_demo_row()
    model = load_stage_a_model()
    feature_names = list(model.feature_names_in_)
    features = _row_to_features(demo_row, feature_names)
    stage_b_material = normalise_stage_b_material(str(demo_row["material"]))
    measured_ap = lookup_measured_ap(stage_b_material)

    print(f"Demo component (dataset row {demo_row['component_id']}):")
    print(f"  On-chain ID      : {TEST_COMPONENT_ID}")
    print(f"  Dataset material : {demo_row['material']} -> Stage B '{stage_b_material}'")
    print(f"  Measured test AP : {measured_ap:.3f} (Table 4, reference only)")
    print()

    registry_deployment = json.loads(REGISTRY_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
    w3 = _connect()
    oracle = Account.from_key(_load_key(MANUFACTURER_KEY_PATH))
    registry = w3.eth.contract(
        address=registry_deployment["contract_address"],
        abi=registry_deployment["abi"],
    )

    print("--- Register component (if needed) ---")
    _ensure_component_registered(w3, registry, oracle)
    print()

    # Stage A - real XGBoost.
    print("--- Stage A: XGBoost waste-hotspot forecast ---")
    prob = stage_a_probability(features)
    high_risk, score = stage_a_verdict(features)
    print(f"  P(high_waste) = {prob:.4f}")
    print(f"  highRisk      = {high_risk}")
    print(f"  score (0-100) = {score}")
    a_out = {"highRisk": high_risk, "score": score, "probability": round(prob, 4)}
    print()

    # Stage B - calibrated test AP only (no live inference).
    print("--- Stage B: calibrated test-set AP ---")
    contaminated, b_confidence, source = stage_b_verdict(stage_b_material, DEMO_CONDITION_SCORE)
    print(f"  source            = {source}")
    print(f"  measured AP (base)  = {measured_ap:.3f}")
    print(f"  condition score     = {DEMO_CONDITION_SCORE}")
    print(f"  confidence (0-100)  = {b_confidence}")
    print(f"  contaminated        = {contaminated}")
    b_out = {
        "contaminated": contaminated,
        "confidence": b_confidence,
        "source": source,
        "confidence_float": round(b_confidence / 100.0, 4),
        "material": stage_b_material,
        "measured_ap": measured_ap,
    }
    print()

    provenance = {
        "shipmentStatus": "manufactured",
        "componentType": "pipe_run",
        "age_days": 21,
    }

    print("--- Stage C: disposition decision ---")
    c_out = stage_c_verdict(
        material=stage_b_material,
        condition=DEMO_CONDITION_SCORE,
        stage_b_confidence=b_out["confidence_float"],
        recovery=None,
        provenance=provenance,
    )
    print(f"  decision   : {c_out['decision']}")
    print(f"  confidence : {c_out['confidence']}")
    print(f"  reason     : {c_out['reason'][:120]}...")
    print()

    print("--- Submit model-derived verdicts on-chain ---")
    events = submit_verdicts_onchain(TEST_COMPONENT_ID, a_out, b_out, c_out)
    print()

    # Closed-loop trace - on-chain values must match model outputs above.
    print("=" * 72)
    print("CLOSED LOOP TRACE")
    print("=" * 72)

    erp_on_chain = (
        events["ERPNotification"][0]["args"]["score"] if events.get("ERPNotification") else None
    )
    if high_risk and erp_on_chain is not None:
        assert erp_on_chain == score, f"ERP score mismatch: model={score} chain={erp_on_chain}"
        print(
            f"Stage A model P(high_waste)={prob:.4f} -> score {score} "
            f"-> ERPNotification fired on-chain with score={erp_on_chain} [MATCH]"
        )
    else:
        print(
            f"Stage A model P(high_waste)={prob:.4f} -> score {score} "
            f"-> {'no ERP event (highRisk=false)' if not high_risk else 'ERP pending'}"
        )

    batch_on_chain = (
        events["BatchRejected"][0]["args"]["confidence"]
        if events.get("BatchRejected")
        else None
    )
    if contaminated and batch_on_chain is not None:
        assert batch_on_chain == b_confidence, (
            f"Batch confidence mismatch: model={b_confidence} chain={batch_on_chain}"
        )
        print(
            f"Stage B source={source}, confidence={b_confidence} "
            f"-> BatchRejected fired on-chain with confidence={batch_on_chain} [MATCH]"
        )
    else:
        print(
            f"Stage B source={source}, confidence={b_confidence}, contaminated={contaminated} "
            f"-> BatchRejected {'fired' if batch_on_chain is not None else 'not emitted'}"
        )

    disp_on_chain = events["DispositionRecorded"][0]["args"]["decision"]
    assert disp_on_chain == c_out["decision"], (
        f"Disposition mismatch: model={c_out['decision']} chain={disp_on_chain}"
    )
    print(
        f"Stage C decided {c_out['decision']} "
        f"-> DispositionRecorded on-chain with decision={disp_on_chain} [MATCH]"
    )
    print(f"Compliance certificate issued: certId={events.get('cert_id')}")
    print()

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "component_id": TEST_COMPONENT_ID,
        "dataset_row_id": str(demo_row["component_id"]),
        "stage_a_model_path": str(STAGE_A_MODEL_PATH),
        "stage_a_encoders_path": str(STAGE_A_ENCODERS_PATH),
        "stage_a": a_out,
        "stage_b": b_out,
        "stage_c": c_out,
        "on_chain_events": {
            "ERPNotification": [
                {k: (v.hex() if hasattr(v, "hex") else v) for k, v in e["args"].items()}
                for e in events.get("ERPNotification", [])
            ],
            "BatchRejected": [
                {k: (v.hex() if hasattr(v, "hex") else v) for k, v in e["args"].items()}
                for e in events.get("BatchRejected", [])
            ],
            "DispositionRecorded": [
                {k: (v.hex() if hasattr(v, "hex") else v) for k, v in e["args"].items()}
                for e in events.get("DispositionRecorded", [])
            ],
            "CertificateIssued": [
                {k: (v.hex() if hasattr(v, "hex") else v) for k, v in e["args"].items()}
                for e in events.get("CertificateIssued", [])
            ],
        },
    }
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Run summary: {OUTPUT_PATH}")
    print("=" * 72)
    print("INTEGRATION TEST COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
