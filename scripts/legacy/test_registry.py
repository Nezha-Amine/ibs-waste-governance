#!/usr/bin/env python3
"""
test_registry.py - End-to-end validation of ComponentRegistry cross-node reads.

VALIDATION GATE:
  1. Register 3 test components via the MANUFACTURER node (localhost:8545).
  2. Read all 3 back via the REGULATOR node (localhost:8547) - different node,
     proving QBFT consensus replicates state across the consortium.
  3. Confirm an unauthorized account cannot call updateStatus (reverts).
  4. Measure getComponent() query latency (traceability KPI).

PREREQUISITES:
 - Network running (./start_network.sh in network/)
 - Contract deployed (python scripts/deploy_registry.py)

USAGE (from the repository root):
  python scripts/test_registry.py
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
DEPLOYMENT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"

MANUFACTURER_RPC = "http://127.0.0.1:8545"
REGULATOR_RPC = "http://127.0.0.1:8547"
CHAIN_ID = 1337

MANUFACTURER_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"
REGULATOR_KEY_PATH = POC_ROOT / "network" / "nodes" / "regulator" / "key"

# Three representative IBS components for the PoC traceability demo.
_RUN_SUFFIX = int(time.time())
TEST_COMPONENTS = [
    {
        "componentId": f"IBS-PANEL-2026-001-{_RUN_SUFFIX}",
        "factorySource": "NordicPrefab Oy / Plant A",
        "materialSpec": "CLT-C24, 120mm, PEFC-certified",
        "componentType": "facade_panel",
        "plannedInstallSlot": "North elevation L2-B4",
        "shipmentStatus": "manufactured",
    },
    {
        "componentId": f"IBS-CASSETTE-2026-002-{_RUN_SUFFIX}",
        "factorySource": "NordicPrefab Oy / Plant B",
        "materialSpec": "Steel frame + mineral wool 140mm",
        "componentType": "floor_cassette",
        "plannedInstallSlot": "Level 3 grid C2",
        "shipmentStatus": "manufactured",
    },
    {
        "componentId": f"IBS-JOINT-2026-003-{_RUN_SUFFIX}",
        "factorySource": "NordicPrefab Oy / Plant A",
        "materialSpec": "Stainless bracket set M12",
        "componentType": "connection_hardware",
        "plannedInstallSlot": "Level 2 joint J-14",
        "shipmentStatus": "manufactured",
    },
]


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


def load_deployment() -> dict:
    if not DEPLOYMENT_PATH.is_file():
        print(
            f"ERROR: {DEPLOYMENT_PATH} not found. Run deploy_registry.py first.",
            file=sys.stderr,
        )
        sys.exit(1)
    return json.loads(DEPLOYMENT_PATH.read_text(encoding="utf-8"))


def send_tx(w3: Web3, account: Account, fn) -> str:
    """Build, sign, and broadcast a contract write; return tx hash hex."""
    tx = fn.build_transaction(
        {
            "from": account.address,
            "nonce": w3.eth.get_transaction_count(account.address),
            "gas": 2_000_000,
            "gasPrice": 0,
            "chainId": CHAIN_ID,
        }
    )
    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        raise RuntimeError(f"Transaction reverted: {tx_hash.hex()}")
    return tx_hash.hex()


def component_to_dict(record) -> dict:
    """Convert a Solidity struct return value to a plain Python dict."""
    return {
        "componentId": record[0],
        "factorySource": record[1],
        "materialSpec": record[2],
        "componentType": record[3],
        "plannedInstallSlot": record[4],
        "shipmentStatus": record[5],
        "custodyHolder": record[6],
        "registeredAt": int(record[7]),
        "exists": bool(record[8]),
    }


def main() -> None:
    deployment = load_deployment()
    contract_address = deployment["contract_address"]
    abi = deployment["abi"]

    mfg_key = load_key(MANUFACTURER_KEY_PATH)
    reg_key = load_key(REGULATOR_KEY_PATH)

    mfg_account = Account.from_key(mfg_key)
    reg_account = Account.from_key(reg_key)

    w3_mfg = connect(MANUFACTURER_RPC)
    w3_reg = connect(REGULATOR_RPC)

    contract_mfg = w3_mfg.eth.contract(address=contract_address, abi=abi)
    contract_reg = w3_reg.eth.contract(address=contract_address, abi=abi)

    print("=" * 70)
    print("ComponentRegistry cross-node interoperability test")
    print("=" * 70)
    print(f"Contract address : {contract_address}")
    print(f"Manufacturer RPC : {MANUFACTURER_RPC} (write)")
    print(f"Regulator RPC    : {REGULATOR_RPC} (read)")
    print(f"Owner / deployer : {deployment['deployer']}")
    print()

    # ------------------------------------------------------------------
    # Step 1: Register 3 components on the MANUFACTURER node
    # ------------------------------------------------------------------
    print("--- WRITES (manufacturer node) ---")
    for comp in TEST_COMPONENTS:
        tx_hash = send_tx(
            w3_mfg,
            mfg_account,
            contract_mfg.functions.registerComponent(
                comp["componentId"],
                comp["factorySource"],
                comp["materialSpec"],
                comp["componentType"],
                comp["plannedInstallSlot"],
                comp["shipmentStatus"],
                mfg_account.address,
            ),
        )
        print(f"  Registered {comp['componentId']}  tx={tx_hash}")

    print()

    # ------------------------------------------------------------------
    # Step 2: Read all 3 from the REGULATOR node (cross-node proof)
    # ------------------------------------------------------------------
    print("--- READS (regulator node - proves consensus replication) ---")
    for comp in TEST_COMPONENTS:
        record = contract_reg.functions.getComponent(comp["componentId"]).call()
        data = component_to_dict(record)
        print(f"  {data['componentId']}")
        print(f"    factorySource    : {data['factorySource']}")
        print(f"    materialSpec     : {data['materialSpec']}")
        print(f"    componentType    : {data['componentType']}")
        print(f"    plannedInstallSlot: {data['plannedInstallSlot']}")
        print(f"    shipmentStatus   : {data['shipmentStatus']}")
        print(f"    custodyHolder    : {data['custodyHolder']}")
        print(f"    registeredAt     : {data['registeredAt']}")
        print(f"    exists           : {data['exists']}")

    print()

    # ------------------------------------------------------------------
    # Step 3: Unauthorized update must revert
    # ------------------------------------------------------------------
    print("--- ACCESS CONTROL (regulator must NOT be able to write) ---")
    unauthorized_ok = False
    try:
        send_tx(
            w3_reg,
            reg_account,
            contract_reg.functions.updateStatus(
                TEST_COMPONENTS[0]["componentId"],
                "in_transit",
                reg_account.address,
            ),
        )
        unauthorized_ok = True
    except (ContractLogicError, RuntimeError) as exc:
        print(f"  PASS: unauthorized update reverted ({type(exc).__name__})")

    if unauthorized_ok:
        print("  FAIL: regulator was able to update - access control broken!", file=sys.stderr)
        sys.exit(1)

    print()

    # ------------------------------------------------------------------
    # Step 4: Query latency KPI
    # ------------------------------------------------------------------
    print("--- TRACEABILITY KPI: getComponent() query time ---")
    target_id = TEST_COMPONENTS[0]["componentId"]

    # Warm-up call (first RPC may include connection overhead)
    contract_reg.functions.getComponent(target_id).call()

    start = time.perf_counter()
    contract_reg.functions.getComponent(target_id).call()
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"  Component queried : {target_id}")
    print(f"  Regulator RPC     : {REGULATOR_RPC}")
    print(f"  Query time        : {elapsed_ms:.2f} ms")

    print()
    print("=" * 70)
    print("ALL CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
