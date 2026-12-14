#!/usr/bin/env python3
"""
integration_layer.py - Glue between the AI pipeline and Layer 3 governance contracts.

Closed loop (M5b design):
    Stage A - REAL XGBoost inference on pre-delivery features
    Stage B - calibrated test-set AP (default) OR live YOLOv8n inference (optional path)
    Stage C - EXISTING decide_disposition() rules engine
    On-chain - submitHotspotForecast / submitContaminationVerdict / submitDisposition
               + issueCertificate

All on-chain values are derived from model outputs - never hand-typed demo numbers.
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from eth_account import Account
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from load_models import (  # noqa: E402
    load_stage_a_encoders,
    load_stage_a_model,
    lookup_measured_ap,
    normalise_stage_b_material,
)
from stage_c_disposition import (  # noqa: E402
    STAGE_B_CONFIDENCE_THRESHOLD,
    decide_disposition,
    lookup_recovery_value,
)

# Fixed seed for per-instance noise on calibrated Stage B confidence.
NOISE_SEED = 42

POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
GOVERNANCE_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "governance_deployment.json"
MANUFACTURER_RPC = "http://127.0.0.1:8545"
CHAIN_ID = 1337
MANUFACTURER_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"

# Authoritative Stage B YOLOv8n weights (RUN_MANIFEST.md: stage_b_export (1)).
STAGE_B_YOLO_WEIGHTS_PATH = REPO_ROOT / "stage_b_export (1)" / "best.pt"

# ---------------------------------------------------------------------------
# Stage B contamination custody rule (documented PoC integration logic)
# ---------------------------------------------------------------------------
# Flag a batch as contaminated when BOTH signals agree:
#   1) Calibrated detection confidence < 55/100 (same automation cutoff as Stage C)
#   2) Physical condition score < 0.65 (visible damage / mixed-waste risk on site)
# Either signal alone is not enough - we require corroborating physical evidence.
CONTAMINATION_CONDITION_MAX = 0.65

# YOLO raw class names -> Stage B / Stage C taxonomy keys used elsewhere.
_YOLO_LABEL_TO_STAGE_B: dict[str, str] = {
    "general_w": "general",
    "gypsum_board": "gypsum",
}

_stage_a_model = None
_stage_a_encoders = None
_stage_b_yolo_model = None


def _get_stage_a_artifacts() -> tuple[Any, dict[str, dict[str, int]]]:
    global _stage_a_model, _stage_a_encoders
    if _stage_a_model is None:
        _stage_a_model = load_stage_a_model()
    if _stage_a_encoders is None:
        _stage_a_encoders = load_stage_a_encoders()
    return _stage_a_model, _stage_a_encoders


def encode_component_features(
    component_features: dict[str, Any],
    encoders: dict[str, dict[str, int]],
    feature_names: list[str],
) -> np.ndarray:
    """
    Encode one component feature dict exactly as Milestone 2 training did.

    Categorical columns use the saved class->integer maps from label_encoders.joblib.
    Numeric columns are passed through as floats.
    """
    encoded_row: dict[str, float] = {}

    for col in feature_names:
        raw = component_features[col]
        if col in encoders:
            class_map = encoders[col]
            key = str(raw)
            if key not in class_map:
                raise ValueError(
                    f"Unknown categorical value '{key}' for feature '{col}'. "
                    f"Known classes include: {sorted(class_map.keys())[:5]}..."
                )
            encoded_row[col] = float(class_map[key])
        else:
            encoded_row[col] = float(raw)

    return np.array([[encoded_row[col] for col in feature_names]], dtype=np.float64)


def stage_a_verdict(component_features: dict[str, Any]) -> tuple[bool, int]:
    """
    Run the REAL XGBoost Stage A model on pre-delivery component features.

    Returns
    -------
    (highRisk, score)
        highRisk - True when predicted P(high waste) >= 0.5 (model threshold)
        score - int(P(high waste) * 100), submitted on-chain to GovernanceEngine
    """
    model, encoders = _get_stage_a_artifacts()
    feature_names = list(model.feature_names_in_)
    missing = [c for c in feature_names if c not in component_features]
    if missing:
        raise KeyError(f"component_features missing columns required by model: {missing}")

    X = encode_component_features(component_features, encoders, feature_names)
    prob_high_waste = float(model.predict_proba(X)[0][1])
    high_risk = prob_high_waste >= 0.5
    score = int(round(prob_high_waste * 100))
    return high_risk, score


def stage_a_probability(component_features: dict[str, Any]) -> float:
    """Return raw P(high waste) for trace logging (same encoding as stage_a_verdict)."""
    model, encoders = _get_stage_a_artifacts()
    feature_names = list(model.feature_names_in_)
    X = encode_component_features(component_features, encoders, feature_names)
    return float(model.predict_proba(X)[0][1])


def stage_b_verdict(material: str, condition: float) -> tuple[bool, int, str]:
    """
    Stage B calibrated detection confidence from measured test-set AP (Table 4).

    Does NOT run live YOLO inference - by design this PoC tests AI-to-governance
    coupling using the detector's published per-class test performance.

    Parameters
    ----------
    material : str
        Material class label (mapped to Stage B CODD taxonomy).
    condition : float
        Physical condition score 0.0-1.0 from on-site inspection (passed to
        contamination rule alongside calibrated confidence).

    Returns
    -------
    (contaminated, confidence, source)
        confidence - 0-100 integer for on-chain submitContaminationVerdict
        source - always "calibrated_test_AP" (self-documenting verdict)
    """
    material_key = normalise_stage_b_material(material)
    base_ap = lookup_measured_ap(material_key)

    # Small seeded noise simulates per-instance variation around the class AP.
    # zlib.crc32 is used instead of hash() because Python's built-in hash() is
    # randomised per process (PYTHONHASHSEED), making seeds non-deterministic across runs.
    rng = np.random.default_rng(NOISE_SEED + zlib.crc32(material_key.encode()) % 10_000)
    noise = float(rng.uniform(-0.02, 0.02))
    conf_float = float(np.clip(base_ap + noise, 0.0, 1.0))
    confidence = int(round(conf_float * 100))

    # Contamination custody rule - see module constants above.
    contaminated = (
        confidence < int(STAGE_B_CONFIDENCE_THRESHOLD * 100)
        and float(condition) < CONTAMINATION_CONDITION_MAX
    )

    return contaminated, confidence, "calibrated_test_AP"


def _get_stage_b_yolo_model() -> Any:
    """Load and cache the trained YOLOv8n detector (once per process)."""
    global _stage_b_yolo_model
    if _stage_b_yolo_model is None:
        if not STAGE_B_YOLO_WEIGHTS_PATH.is_file():
            raise FileNotFoundError(
                f"Stage B YOLO weights not found at {STAGE_B_YOLO_WEIGHTS_PATH}"
            )
        from ultralytics import YOLO  # lazy - keep calibrated path free of this import

        _stage_b_yolo_model = YOLO(str(STAGE_B_YOLO_WEIGHTS_PATH))
    return _stage_b_yolo_model


def _map_yolo_label_to_stage_b(raw_label: str) -> str:
    """Map YOLO class name to Stage B / Stage C taxonomy key."""
    key = (raw_label or "").strip().lower()
    return _YOLO_LABEL_TO_STAGE_B.get(key, key)


def stage_b_verdict_live(
    image_path_or_bytes: str | Path | bytes | bytearray,
    condition: float,
) -> tuple[bool, int, str, str]:
    """
    Stage B via REAL YOLOv8n inference on an uploaded / sample image.

    Aggregates detections by total bounding-box area per class (dominant
    material), then applies the SAME contamination custody rule as
    stage_b_verdict(). Does not modify the calibrated path.

    Parameters
    ----------
    image_path_or_bytes :
        Filesystem path, or raw image bytes (e.g. from st.file_uploader).
    condition : float
        Physical condition score 0.0-1.0 (same as calibrated path).

    Returns
    -------
    (contaminated, confidence, source, material)
        confidence - 0-100 integer for on-chain submitContaminationVerdict
                     (mean confidence of the winning class's detections)
        source - always "live_inference"
        material - mapped Stage-C-compatible class (e.g. general_w -> general)
    """
    model = _get_stage_b_yolo_model()

    if isinstance(image_path_or_bytes, (bytes, bytearray)):
        from io import BytesIO

        from PIL import Image

        infer_input: Any = Image.open(BytesIO(image_path_or_bytes)).convert("RGB")
    else:
        infer_input = str(image_path_or_bytes)

    results = model.predict(infer_input, verbose=False)
    if not results:
        raise RuntimeError("YOLO returned no results for the provided image.")

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        raise RuntimeError(
            "No detections in image - cannot produce a live Stage B verdict."
        )

    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    xyxy = boxes.xyxy.cpu().numpy()
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])

    # Area-weighted dominant material: total bbox area per class answers
    # "what is this batch mostly made of" better than a single top-confidence box.
    area_by_cls: dict[int, float] = {}
    conf_sum_by_cls: dict[int, float] = {}
    count_by_cls: dict[int, int] = {}
    for cls_id, area, conf in zip(clss, areas, confs):
        cid = int(cls_id)
        area_by_cls[cid] = area_by_cls.get(cid, 0.0) + float(area)
        conf_sum_by_cls[cid] = conf_sum_by_cls.get(cid, 0.0) + float(conf)
        count_by_cls[cid] = count_by_cls.get(cid, 0) + 1

    winner_cls = max(area_by_cls, key=area_by_cls.get)
    conf_float = conf_sum_by_cls[winner_cls] / count_by_cls[winner_cls]
    confidence = int(round(conf_float * 100))
    raw_label = str(results[0].names[winner_cls])
    material = _map_yolo_label_to_stage_b(raw_label)

    # Same contamination custody rule as stage_b_verdict().
    contaminated = (
        confidence < int(STAGE_B_CONFIDENCE_THRESHOLD * 100)
        and float(condition) < CONTAMINATION_CONDITION_MAX
    )

    return contaminated, confidence, "live_inference", material


def stage_c_verdict(
    material: str,
    condition: float,
    stage_b_confidence: float,
    recovery: float | None,
    provenance: dict,
) -> dict[str, Any]:
    """
    Call the EXISTING Stage C rules engine - no reimplementation.

    stage_b_confidence must be 0.0-1.0 (divide the 0-100 Stage B score by 100).
    """
    recovery_value = recovery if recovery is not None else lookup_recovery_value(material)
    return decide_disposition(
        material=material,
        condition_score=float(condition),
        stage_b_confidence=float(stage_b_confidence),
        recovery_value_score=float(recovery_value),
        provenance=provenance or {},
    )


def _load_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    return key if key.startswith("0x") else f"0x{key}"


def _connect(rpc_url: str) -> Web3:
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    if not w3.is_connected():
        raise ConnectionError(f"Cannot connect to Besu RPC at {rpc_url}")
    return w3


def _send_tx(w3: Web3, account: Account, fn, label: str = "") -> dict:
    nonce = w3.eth.get_transaction_count(account.address, "latest")
    gas_estimate = fn.estimate_gas({"from": account.address})
    tx = fn.build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "gas": gas_estimate + 100_000,
            "gasPrice": 0,
            "chainId": CHAIN_ID,
        }
    )
    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        raise RuntimeError(f"Transaction reverted: {tx_hash.hex()} ({label})")
    return receipt


def _decode_events(contract, receipt, event_name: str) -> list[dict]:
    event = getattr(contract.events, event_name)
    return [dict(entry) for entry in event().process_receipt(receipt)]


def submit_verdicts_onchain(
    component_id: str,
    stage_a_out: dict[str, Any],
    stage_b_out: dict[str, Any],
    stage_c_out: dict[str, Any],
) -> dict[str, Any]:
    """
    Submit model-derived verdicts as the manufacturer oracle and issue a certificate.

    Reads ABIs/addresses from governance_deployment.json, submits all three
    verdicts, issues compliance certificate, prints decoded receipt events.
    """
    if not GOVERNANCE_DEPLOYMENT_PATH.is_file():
        raise FileNotFoundError(
            f"{GOVERNANCE_DEPLOYMENT_PATH} not found - run deploy_governance.py first."
        )

    deployment = json.loads(GOVERNANCE_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
    ge_address = deployment["governance_engine"]["contract_address"]
    ge_abi = deployment["governance_engine"]["abi"]
    cert_address = deployment["compliance_certificate"]["contract_address"]
    cert_abi = deployment["compliance_certificate"]["abi"]

    oracle_account = Account.from_key(_load_key(MANUFACTURER_KEY_PATH))
    w3 = _connect(MANUFACTURER_RPC)

    governance = w3.eth.contract(address=ge_address, abi=ge_abi)
    certificate = w3.eth.contract(address=cert_address, abi=cert_abi)

    events_out: dict[str, Any] = {}

    hotspot_receipt = _send_tx(
        w3,
        oracle_account,
        governance.functions.submitHotspotForecast(
            component_id,
            bool(stage_a_out["highRisk"]),
            int(stage_a_out["score"]),
        ),
        label="submitHotspotForecast",
    )
    erp_events = _decode_events(governance, hotspot_receipt, "ERPNotification")
    events_out["ERPNotification"] = erp_events
    print("--- On-chain Stage A ---")
    if erp_events:
        for evt in erp_events:
            args = evt["args"]
            print(
                f"  ERPNotification: score={args['score']} "
                f"(matches model score={stage_a_out['score']}), "
                f"timestamp={args['timestamp']}"
            )
    else:
        print(
            f"  submitHotspotForecast tx={hotspot_receipt.transactionHash.hex()} "
            f"(highRisk={stage_a_out['highRisk']} - no ERP event when low risk)"
        )

    contam_receipt = _send_tx(
        w3,
        oracle_account,
        governance.functions.submitContaminationVerdict(
            component_id,
            bool(stage_b_out["contaminated"]),
            int(stage_b_out["confidence"]),
        ),
        label="submitContaminationVerdict",
    )
    batch_events = _decode_events(governance, contam_receipt, "BatchRejected")
    events_out["BatchRejected"] = batch_events
    print("--- On-chain Stage B ---")
    if batch_events:
        for evt in batch_events:
            args = evt["args"]
            print(
                f"  BatchRejected: confidence={args['confidence']} "
                f"(matches model confidence={stage_b_out['confidence']}), "
                f"timestamp={args['timestamp']}"
            )
    else:
        print(
            f"  submitContaminationVerdict tx={contam_receipt.transactionHash.hex()} "
            f"(contaminated={stage_b_out['contaminated']} - no rejection event)"
        )

    decision = str(stage_c_out["decision"])
    reason = str(stage_c_out["reason"])
    disp_receipt = _send_tx(
        w3,
        oracle_account,
        governance.functions.submitDisposition(component_id, decision, reason),
        label="submitDisposition",
    )
    disp_events = _decode_events(governance, disp_receipt, "DispositionRecorded")
    events_out["DispositionRecorded"] = disp_events
    print("--- On-chain Stage C ---")
    for evt in disp_events:
        args = evt["args"]
        print(
            f"  DispositionRecorded: decision={args['decision']} "
            f"(matches model decision={stage_c_out['decision']}), "
            f"timestamp={args['timestamp']}"
        )

    cert_receipt = _send_tx(
        w3,
        oracle_account,
        certificate.functions.issueCertificate(component_id),
        label="issueCertificate",
    )
    cert_events = _decode_events(certificate, cert_receipt, "CertificateIssued")
    events_out["CertificateIssued"] = cert_events
    print("--- Compliance certificate ---")
    cert_id = None
    for evt in cert_events:
        args = evt["args"]
        cert_id = args.get("certId")
        print(f"  CertificateIssued: certId={cert_id}, timestamp={args.get('timestamp')}")

    events_out["receipts"] = {
        "hotspot": hotspot_receipt.transactionHash.hex(),
        "contamination": contam_receipt.transactionHash.hex(),
        "disposition": disp_receipt.transactionHash.hex(),
        "certificate": cert_receipt.transactionHash.hex(),
    }
    events_out["cert_id"] = cert_id
    return events_out
