#!/usr/bin/env python3
"""
test_governance.py - End-to-end validation of Layer 3 governance contracts.

VALIDATION GATE (simulated AI verdicts - no real models yet):
  1. Register a fresh test component in ComponentRegistry.
  2. As oracle: submit high-risk hotspot forecast → verify ERPNotification event.
  3. As oracle: submit contamination verdict (contaminated=true) → verify isRejected
     and BatchRejected event.
  4. As oracle: submit disposition ("RECYCLE") → verify DispositionRecorded event.
  5. Issue compliance certificate → verify CertificateIssued, read certificate back,
     measure + print issue time (KPI 3 evidence).
  6. Attempt each oracle-only function from regulator (non-oracle) → all must revert.

PREREQUISITES:
 - Network running (./start_network.sh in network/)
 - Registry deployed (python scripts/deploy_registry.py)
 - Governance deployed (python scripts/deploy_governance.py)

USAGE (from the repository root):
  python scripts/test_governance.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from eth_account import Account
from web3 import Web3
from web3.exceptions import ContractLogicError
from web3.middleware import ExtraDataToPOAMiddleware

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REGISTRY_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"
GOVERNANCE_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "governance_deployment.json"

MANUFACTURER_RPC = "http://127.0.0.1:8545"
CHAIN_ID = 1337

MANUFACTURER_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"
REGULATOR_KEY_PATH = POC_ROOT / "network" / "nodes" / "regulator" / "key"

# Unique test component for this governance run (avoids collisions with registry tests).
TEST_COMPONENT_ID = "IBS-GOV-TEST-2026-001"


def load_key(path: Path) -> str:
    key = path.read_text(encoding="utf-8").strip()
    return key if key.startswith("0x") else f"0x{key}"


def connect(rpc_url: str) -> Web3:
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
    if not w3.is_connected():
        print(f"ERROR: Cannot connect to {rpc_url}", file=sys.stderr)
        sys.exit(1)
    return w3


def load_json(path: Path, label: str) -> dict:
    if not path.is_file():
        print(f"ERROR: {path} not found. Run {label} first.", file=sys.stderr)
        sys.exit(1)
    return json.loads(path.read_text(encoding="utf-8"))


def send_tx(w3: Web3, account: Account, fn, label: str = "") -> dict:
    """Build, sign, broadcast a contract write; return the transaction receipt."""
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


def expect_revert(w3: Web3, account: Account, fn, label: str) -> bool:
    """Return True if the transaction reverts (expected for unauthorized calls)."""
    try:
        send_tx(w3, account, fn, label=label)
        return False
    except (ContractLogicError, RuntimeError, ValueError) as exc:
        print(f"  PASS: {label} reverted ({type(exc).__name__}: {exc})")
        return True


def process_event(contract, receipt, event_name: str) -> list[dict]:
    """Decode named contract events from a transaction receipt."""
    event = getattr(contract.events, event_name)
    return [dict(entry) for entry in event().process_receipt(receipt)]


def print_event(name: str, event_data: dict, component_id: str = "") -> None:
    """Pretty-print a decoded event for the validation report."""
    print(f"  EVENT {name}:")
    if component_id:
        print(f"    componentId (human-readable): {component_id}")
    for key, value in event_data.get("args", {}).items():
        if key == "componentId" and isinstance(value, (bytes, bytearray)):
            # Indexed string params appear as keccak256 hash in the event topic.
            print(f"    componentId (indexed topic hash): 0x{value.hex()}")
        else:
            print(f"    {key}: {value}")


def main() -> None:
    registry_deployment = load_json(REGISTRY_DEPLOYMENT_PATH, "deploy_registry.py")
    governance_deployment = load_json(GOVERNANCE_DEPLOYMENT_PATH, "deploy_governance.py")

    registry_address = registry_deployment["contract_address"]
    registry_abi = registry_deployment["abi"]

    ge_info = governance_deployment["governance_engine"]
    cert_info = governance_deployment["compliance_certificate"]
    ge_address = ge_info["contract_address"]
    ge_abi = ge_info["abi"]
    cert_address = cert_info["contract_address"]
    cert_abi = cert_info["abi"]
    oracle_address = governance_deployment["oracle"]

    mfg_key = load_key(MANUFACTURER_KEY_PATH)
    reg_key = load_key(REGULATOR_KEY_PATH)

    oracle_account = Account.from_key(mfg_key)
    regulator_account = Account.from_key(reg_key)

    w3 = connect(MANUFACTURER_RPC)

    registry = w3.eth.contract(address=registry_address, abi=registry_abi)
    governance = w3.eth.contract(address=ge_address, abi=ge_abi)
    certificate = w3.eth.contract(address=cert_address, abi=cert_abi)

    print("=" * 70)
    print("Layer 3 governance - simulated verdict validation")
    print("=" * 70)
    print(f"ComponentRegistry      : {registry_address}")
    print(f"GovernanceEngine       : {ge_address}")
    print(f"ComplianceCertificate  : {cert_address}")
    print(f"Oracle account         : {oracle_address}")
    print(f"Regulator (non-oracle) : {regulator_account.address}")
    print(f"Test component ID      : {TEST_COMPONENT_ID}")
    print()

    # ------------------------------------------------------------------
    # Step 0: Register a fresh test component (skip if already present)
    # ------------------------------------------------------------------
    print("--- STEP 0: Register test component ---")
    try:
        existing = registry.functions.getComponent(TEST_COMPONENT_ID).call()
        if existing[8]:  # exists flag
            print(f"  Reusing already-registered component: {TEST_COMPONENT_ID}")
    except ContractLogicError:
        reg_receipt = send_tx(
            w3,
            oracle_account,
            registry.functions.registerComponent(
                TEST_COMPONENT_ID,
                "NordicPrefab Oy / Plant A",
                "CLT-C24, 120mm, PEFC-certified",
                "facade_panel",
                "Governance test slot L1",
                "manufactured",
                oracle_account.address,
            ),
            label="registerComponent",
        )
        print(f"  Registered {TEST_COMPONENT_ID}  tx={reg_receipt.transactionHash.hex()}")
    print()

    # ------------------------------------------------------------------
    # Step 1: Stage A - high-risk hotspot forecast → ERPNotification
    # ------------------------------------------------------------------
    print("--- STEP 1: Stage A - submitHotspotForecast (highRisk=true) ---")
    hotspot_receipt = send_tx(
        w3,
        oracle_account,
        governance.functions.submitHotspotForecast(TEST_COMPONENT_ID, True, 87),
        label="submitHotspotForecast",
    )
    hotspot_events = process_event(governance, hotspot_receipt, "ERPNotification")
    erp_found = False
    for evt in hotspot_events:
        erp_found = True
        print_event("ERPNotification", evt, TEST_COMPONENT_ID)
    if not erp_found:
        print("  FAIL: ERPNotification event not found in receipt logs", file=sys.stderr)
        sys.exit(1)
    print(f"  PASS: ERPNotification emitted  tx={hotspot_receipt.transactionHash.hex()}")
    print()

    # ------------------------------------------------------------------
    # Step 2: Stage B - contamination verdict → BatchRejected + isRejected
    # ------------------------------------------------------------------
    print("--- STEP 2: Stage B - submitContaminationVerdict (contaminated=true) ---")
    contam_receipt = send_tx(
        w3,
        oracle_account,
        governance.functions.submitContaminationVerdict(TEST_COMPONENT_ID, True, 92),
        label="submitContaminationVerdict",
    )
    contam_events = process_event(governance, contam_receipt, "BatchRejected")
    batch_found = False
    for evt in contam_events:
        batch_found = True
        print_event("BatchRejected", evt, TEST_COMPONENT_ID)
    if not batch_found:
        print("  FAIL: BatchRejected event not found in receipt logs", file=sys.stderr)
        sys.exit(1)

    rejected = governance.functions.isRejected(TEST_COMPONENT_ID).call()
    print(f"  isRejected({TEST_COMPONENT_ID}): {rejected}")
    if not rejected:
        print("  FAIL: isRejected should be true after contamination verdict", file=sys.stderr)
        sys.exit(1)
    print(f"  PASS: BatchRejected emitted and isRejected persists")
    print(f"  tx={contam_receipt.transactionHash.hex()}")
    print()

    # ------------------------------------------------------------------
    # Step 3: Stage C - disposition → DispositionRecorded
    # ------------------------------------------------------------------
    print('--- STEP 3: Stage C - submitDisposition ("RECYCLE") ---')
    disposition_reason = (
        "Simulated Stage C verdict: component condition and material recovery "
        "support routing to C&D recycling stream (PoC test input)."
    )
    disp_receipt = send_tx(
        w3,
        oracle_account,
        governance.functions.submitDisposition(
            TEST_COMPONENT_ID, "RECYCLE", disposition_reason
        ),
        label="submitDisposition",
    )
    disp_events = process_event(governance, disp_receipt, "DispositionRecorded")
    disp_found = False
    for evt in disp_events:
        disp_found = True
        print_event("DispositionRecorded", evt, TEST_COMPONENT_ID)
    if not disp_found:
        print("  FAIL: DispositionRecorded event not found in receipt logs", file=sys.stderr)
        sys.exit(1)
    print(f"  PASS: DispositionRecorded emitted  tx={disp_receipt.transactionHash.hex()}")
    print()

    # ------------------------------------------------------------------
    # Step 4: Issue compliance certificate (KPI 3 timing)
    # ------------------------------------------------------------------
    print("--- STEP 4: Issue compliance certificate (KPI 3) ---")
    kpi_start = time.perf_counter()
    cert_receipt = send_tx(
        w3,
        oracle_account,
        certificate.functions.issueCertificate(TEST_COMPONENT_ID),
        label="issueCertificate",
    )
    kpi_elapsed_s = time.perf_counter() - kpi_start

    cert_events = process_event(certificate, cert_receipt, "CertificateIssued")
    cert_issued_found = False
    cert_id = None
    for evt in cert_events:
        cert_issued_found = True
        cert_id = evt["args"]["certId"]
        print_event("CertificateIssued", evt, TEST_COMPONENT_ID)
    if not cert_issued_found:
        print("  FAIL: CertificateIssued event not found in receipt logs", file=sys.stderr)
        sys.exit(1)

    cert_record = certificate.functions.getCertificate(cert_id).call()
    print("  Certificate record (getCertificate):")
    print(f"    componentId : {cert_record[0]}")
    print(f"    disposition : {cert_record[1]}")
    print(f"    reason      : {cert_record[2]}")
    print(f"    wasRejected : {cert_record[3]}")
    print(f"    issuedAt    : {cert_record[4]}")
    print()
    print(f"  KPI 3 - certificate issue time: {kpi_elapsed_s:.3f} s")
    print(f"  (Research target <=4 hours; on-chain step completes in seconds on this PoC network)")
    print(f"  PASS: CertificateIssued emitted  tx={cert_receipt.transactionHash.hex()}")
    print()

    # ------------------------------------------------------------------
    # Step 5: Non-oracle calls must revert
    # ------------------------------------------------------------------
    print("--- STEP 5: Access control - regulator (non-oracle) must revert ---")
    checks = [
        (
            "submitHotspotForecast",
            governance.functions.submitHotspotForecast(TEST_COMPONENT_ID, True, 50),
        ),
        (
            "submitContaminationVerdict",
            governance.functions.submitContaminationVerdict(TEST_COMPONENT_ID, False, 50),
        ),
        (
            "submitDisposition",
            governance.functions.submitDisposition(TEST_COMPONENT_ID, "DISPOSE", "unauthorized"),
        ),
    ]

    all_reverted = True
    for label, fn in checks:
        if not expect_revert(w3, regulator_account, fn, label=label):
            print(f"  FAIL: {label} succeeded from non-oracle account!", file=sys.stderr)
            all_reverted = False

    if not all_reverted:
        sys.exit(1)

    print()
    print("=" * 70)
    print("ALL GOVERNANCE CHECKS PASSED")
    print("=" * 70)
    print(f"GovernanceEngine address       : {ge_address}")
    print(f"ComplianceCertificate address  : {cert_address}")
    print(f"Test component                 : {TEST_COMPONENT_ID}")
    print(f"isRejected (persistent)        : {rejected}")
    print(f"Certificate ID                 : {cert_id}")
    print(f"KPI 3 certificate issue time   : {kpi_elapsed_s:.3f} s")


if __name__ == "__main__":
    main()
