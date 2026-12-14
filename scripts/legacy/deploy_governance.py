#!/usr/bin/env python3
"""
deploy_governance.py - Compile and deploy Layer 3 governance contracts to Besu.

WHAT THIS SCRIPT DOES:
  1. Reads the deployed ComponentRegistry address from outputs/registry_deployment.json.
  2. Compiles GovernanceEngine.sol and ComplianceCertificate.sol (solcx or Docker fallback).
  3. Deploys GovernanceEngine (passing registry address), then ComplianceCertificate.
  4. Sets the oracle to the manufacturer/deployer account (same key for this PoC).
  5. Writes addresses + ABIs to outputs/governance_deployment.json.

ORACLE KEY (local PoC only):
  For simplicity we use the SAME manufacturer/deployer account as the oracle.
  Production would use a separate dedicated oracle key with minimal on-chain privileges.

DEPLOYER KEY:
  Same as deploy_registry.py - reads ../network/nodes/manufacturer/key
  or DEPLOYER_PRIVATE_KEY env var.

USAGE (from the repository root):
  python scripts/deploy_governance.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from solcx import compile_files, get_installed_solc_versions, install_solc, set_solc_version
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

# ---------------------------------------------------------------------------
# Paths and network endpoints
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
CONTRACTS_DIR = POC_ROOT / "contracts"
GOVERNANCE_CONTRACT = CONTRACTS_DIR / "GovernanceEngine.sol"
CERTIFICATE_CONTRACT = CONTRACTS_DIR / "ComplianceCertificate.sol"
REGISTRY_DEPLOYMENT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"
OUTPUT_PATH = POC_ROOT / "outputs" / "governance_deployment.json"
DEFAULT_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"

MANUFACTURER_RPC = os.environ.get("MANUFACTURER_RPC", "http://127.0.0.1:8545")
CHAIN_ID = 1337
SOLC_VERSION = "0.8.20"


def load_deployer_private_key() -> str:
    """Load deployer key from env var or the manufacturer's generated node key file."""
    env_key = os.environ.get("DEPLOYER_PRIVATE_KEY", "").strip()
    if env_key:
        return env_key if env_key.startswith("0x") else f"0x{env_key}"

    if not DEFAULT_KEY_PATH.is_file():
        print(
            f"ERROR: No deployer key found.\n"
            f"  Set DEPLOYER_PRIVATE_KEY or run generate_network.sh to create:\n"
            f"  {DEFAULT_KEY_PATH}",
            file=sys.stderr,
        )
        sys.exit(1)

    key = DEFAULT_KEY_PATH.read_text(encoding="utf-8").strip()
    return key if key.startswith("0x") else f"0x{key}"


def load_registry_address() -> str:
    """Read ComponentRegistry address from the existing deployment artifact."""
    if not REGISTRY_DEPLOYMENT_PATH.is_file():
        print(
            f"ERROR: {REGISTRY_DEPLOYMENT_PATH} not found. Run deploy_registry.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    deployment = json.loads(REGISTRY_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
    return deployment["contract_address"]


def _solc_optimizer_settings() -> dict:
    """Compiler settings for Besu Berlin EVM (no PUSH0 opcodes)."""
    return {
        "optimizer": {"enabled": True, "runs": 200},
        "viaIR": True,
        "evmVersion": "berlin",
    }


def _compile_with_solcx() -> dict[str, tuple[list[dict], str]]:
    """Compile both contracts using py-solc-x."""
    if SOLC_VERSION not in [str(v) for v in get_installed_solc_versions()]:
        print(f"Installing solc {SOLC_VERSION} via py-solc-x...")
        install_solc(SOLC_VERSION)
    set_solc_version(SOLC_VERSION)

    contract_paths = [str(GOVERNANCE_CONTRACT), str(CERTIFICATE_CONTRACT)]
    print(f"Compiling governance contracts with solcx...")
    compiled = compile_files(
        contract_paths,
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
        **_solc_optimizer_settings(),
    )

    artifacts: dict[str, tuple[list[dict], str]] = {}
    for name in ("GovernanceEngine", "ComplianceCertificate"):
        contract_key = next(k for k in compiled if k.endswith(f":{name}"))
        artifact = compiled[contract_key]
        bytecode = artifact["bin"]
        if not bytecode.startswith("0x"):
            bytecode = f"0x{bytecode}"
        artifacts[name] = (artifact["abi"], bytecode)
    return artifacts


def _compile_with_docker_solc() -> dict[str, tuple[list[dict], str]]:
    """Fallback: compile inside the official ethereum/solc Docker image."""
    print(f"Compiling governance contracts via Docker (ethereum/solc:{SOLC_VERSION})...")

    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{CONTRACTS_DIR}:/contracts",
        f"ethereum/solc:{SOLC_VERSION}",
        "--combined-json",
        "abi,bin",
        "--base-path",
        "/contracts",
        "--optimize",
        "--via-ir",
        "--evm-version",
        "berlin",
        f"/contracts/{GOVERNANCE_CONTRACT.name}",
        f"/contracts/{CERTIFICATE_CONTRACT.name}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError("Docker solc compilation failed")

    payload = json.loads(result.stdout)
    artifacts: dict[str, tuple[list[dict], str]] = {}
    for name, filename in (
        ("GovernanceEngine", GOVERNANCE_CONTRACT.name),
        ("ComplianceCertificate", CERTIFICATE_CONTRACT.name),
    ):
        contract_key = f"{filename}:{name}"
        artifact = payload["contracts"][contract_key]
        raw_abi = artifact["abi"]
        abi = raw_abi if isinstance(raw_abi, list) else json.loads(raw_abi)
        bytecode = artifact["bin"]
        if not bytecode.startswith("0x"):
            bytecode = f"0x{bytecode}"
        artifacts[name] = (abi, bytecode)
    return artifacts


def compile_contracts() -> dict[str, tuple[list[dict], str]]:
    """Compile both Solidity sources and return {name: (abi, bytecode)}."""
    try:
        return _compile_with_solcx()
    except Exception as exc:
        print(f"solcx compile unavailable ({exc}); trying Docker solc fallback...")
        return _compile_with_docker_solc()


def connect_web3(rpc_url: str) -> Web3:
    """Connect to a Besu node and inject POA middleware (required for QBFT)."""
    w3 = Web3(Web3.HTTPProvider(rpc_url))
    w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)

    if not w3.is_connected():
        print(f"ERROR: Cannot connect to {rpc_url}. Is the network running?", file=sys.stderr)
        sys.exit(1)

    return w3


def deploy_contract(
    w3: Web3,
    account,
    abi: list[dict],
    bytecode: str,
    constructor_args: tuple = (),
    label: str = "contract",
) -> tuple[str, str]:
    """Deploy a contract and return (address, tx_hash_hex)."""
    contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    nonce = w3.eth.get_transaction_count(account.address, "latest")
    gas_estimate = contract.constructor(*constructor_args).estimate_gas({"from": account.address})
    gas_limit = gas_estimate + 100_000

    tx = contract.constructor(*constructor_args).build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "gas": gas_limit,
            "gasPrice": 0,
            "chainId": CHAIN_ID,
        }
    )

    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    print(f"  {label} deployment tx submitted: {tx_hash.hex()}")

    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        print(f"ERROR: {label} deployment reverted (status={receipt.status})", file=sys.stderr)
        sys.exit(1)

    address = receipt.contractAddress
    print(f"  {label} deployed at: {address}")
    return address, tx_hash.hex()


def send_contract_tx(w3: Web3, account, fn, label: str = "tx") -> str:
    """Build, sign, broadcast a contract write; return tx hash hex."""
    nonce = w3.eth.get_transaction_count(account.address, "latest")
    gas_estimate = fn.estimate_gas({"from": account.address})
    tx = fn.build_transaction(
        {
            "from": account.address,
            "nonce": nonce,
            "gas": gas_estimate + 50_000,
            "gasPrice": 0,
            "chainId": CHAIN_ID,
        }
    )
    signed = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        print(f"ERROR: {label} reverted (status={receipt.status})", file=sys.stderr)
        sys.exit(1)
    return tx_hash.hex()


def deploy() -> None:
    """Compile, deploy governance contracts, set oracle, persist artifacts."""
    registry_address = load_registry_address()
    artifacts = compile_contracts()

    w3 = connect_web3(MANUFACTURER_RPC)
    private_key = load_deployer_private_key()
    account = w3.eth.account.from_key(private_key)

    print(f"Connected to manufacturer RPC: {MANUFACTURER_RPC}")
    print(f"Chain ID: {w3.eth.chain_id} (expected {CHAIN_ID})")
    print(f"Deployer (manufacturer owner): {account.address}")
    print(f"ComponentRegistry address: {registry_address}")
    print()

    # --- Deploy GovernanceEngine ---
    print("--- Deploying GovernanceEngine ---")
    ge_abi, ge_bytecode = artifacts["GovernanceEngine"]
    ge_address, ge_tx_hash = deploy_contract(
        w3,
        account,
        ge_abi,
        ge_bytecode,
        constructor_args=(registry_address,),
        label="GovernanceEngine",
    )

    # --- Deploy ComplianceCertificate ---
    print("--- Deploying ComplianceCertificate ---")
    cert_abi, cert_bytecode = artifacts["ComplianceCertificate"]
    cert_address, cert_tx_hash = deploy_contract(
        w3,
        account,
        cert_abi,
        cert_bytecode,
        constructor_args=(ge_address,),
        label="ComplianceCertificate",
    )

    # --- Set oracle to deployer (PoC: same account; production would use a dedicated key) ---
    print("--- Setting oracle ---")
    ge_contract = w3.eth.contract(address=ge_address, abi=ge_abi)
    oracle_tx = send_contract_tx(
        w3,
        account,
        ge_contract.functions.setOracle(account.address),
        label="setOracle",
    )
    print(f"  Oracle set to deployer: {account.address}  tx={oracle_tx}")
    print("  NOTE: Production would use a separate dedicated oracle key.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    deployment = {
        "chain_id": CHAIN_ID,
        "deployer": account.address,
        "oracle": account.address,
        "component_registry": registry_address,
        "deployed_via_rpc": MANUFACTURER_RPC,
        "governance_engine": {
            "contract_name": "GovernanceEngine",
            "contract_address": ge_address,
            "transaction_hash": ge_tx_hash,
            "abi": ge_abi,
        },
        "compliance_certificate": {
            "contract_name": "ComplianceCertificate",
            "contract_address": cert_address,
            "transaction_hash": cert_tx_hash,
            "abi": cert_abi,
        },
    }

    OUTPUT_PATH.write_text(json.dumps(deployment, indent=2), encoding="utf-8")
    print()
    print(f"Governance deployment artifact written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    deploy()
