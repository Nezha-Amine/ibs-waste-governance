#!/usr/bin/env python3
"""
deploy_registry.py - Compile and deploy ComponentRegistry.sol to the IBS Besu network.

WHAT THIS SCRIPT DOES:
  1. Compiles ComponentRegistry.sol using solcx (Python wrapper around solc).
  2. Connects to the manufacturer node's JSON-RPC (localhost:8545).
  3. Deploys the contract using the manufacturer's validator private key.
  4. Writes the contract address + ABI to outputs/registry_deployment.json.

DEPLOYER KEY (local PoC only):
  By default we read the manufacturer's node key from:
    ../network/nodes/manufacturer/key
  That file is written by generate_network.sh and lives under network/.
  You may override with the DEPLOYER_PRIVATE_KEY environment variable.

  This is acceptable for a local dev network because the key only controls a
  test validator on chain ID 1337 - never commit real mainnet keys.

USAGE (from the repository root):
  pip install -r requirements.txt
  python scripts/deploy_registry.py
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
CONTRACT_PATH = POC_ROOT / "contracts" / "ComponentRegistry.sol"
OUTPUT_PATH = POC_ROOT / "outputs" / "registry_deployment.json"
DEFAULT_KEY_PATH = POC_ROOT / "network" / "nodes" / "manufacturer" / "key"

# Manufacturer node - where consortium write transactions are submitted.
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


def _solc_optimizer_settings() -> dict:
    """
    Compiler settings for this Besu network (Protocol schedule: Berlin:0 only).
 - via-ir avoids 'stack too deep' with many string fields.
 - evm_version=berlin avoids PUSH0 (0x5f) opcodes that require Shanghai+.
    """
    return {
        "optimizer": {"enabled": True, "runs": 200},
        "viaIR": True,
        "evmVersion": "berlin",
    }


def _compile_with_solcx() -> tuple[list[dict], str]:
    """Compile using py-solc-x (preferred when solc can be downloaded)."""
    if SOLC_VERSION not in [str(v) for v in get_installed_solc_versions()]:
        print(f"Installing solc {SOLC_VERSION} via py-solc-x...")
        install_solc(SOLC_VERSION)
    set_solc_version(SOLC_VERSION)

    print(f"Compiling {CONTRACT_PATH.name} with solcx...")
    compiled = compile_files(
        [str(CONTRACT_PATH)],
        output_values=["abi", "bin"],
        solc_version=SOLC_VERSION,
        **_solc_optimizer_settings(),
    )
    contract_key = next(k for k in compiled if k.endswith(":ComponentRegistry"))
    artifact = compiled[contract_key]
    return artifact["abi"], artifact["bin"]


def _compile_with_docker_solc() -> tuple[list[dict], str]:
    """
    Fallback: compile inside the official ethereum/solc Docker image.
    Used when py-solc-x cannot download solc (e.g. DNS issues on some Windows hosts).
    Docker networking still works because the daemon pulls the image separately.
    """
    contracts_dir = CONTRACT_PATH.parent
    print(f"Compiling {CONTRACT_PATH.name} via Docker (ethereum/solc:{SOLC_VERSION})...")

    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{contracts_dir}:/contracts",
        f"ethereum/solc:{SOLC_VERSION}",
        "--combined-json",
        "abi,bin",
        "--base-path",
        "/contracts",
        "--optimize",
        "--via-ir",
        "--evm-version",
        "berlin",
        f"/contracts/{CONTRACT_PATH.name}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError("Docker solc compilation failed")

    payload = json.loads(result.stdout)
    contract_key = f"{CONTRACT_PATH.name}:ComponentRegistry"
    artifact = payload["contracts"][contract_key]
    raw_abi = artifact["abi"]
    abi = raw_abi if isinstance(raw_abi, list) else json.loads(raw_abi)
    bytecode = artifact["bin"]
    if not bytecode.startswith("0x"):
        bytecode = f"0x{bytecode}"
    return abi, bytecode


def compile_contract() -> tuple[list[dict], str]:
    """Compile the Solidity source and return (abi, bytecode)."""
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


def deploy() -> None:
    """Compile, deploy, and persist deployment artifacts."""
    abi, bytecode = compile_contract()

    w3 = connect_web3(MANUFACTURER_RPC)
    private_key = load_deployer_private_key()
    account = w3.eth.account.from_key(private_key)

    print(f"Connected to manufacturer RPC: {MANUFACTURER_RPC}")
    print(f"Chain ID: {w3.eth.chain_id} (expected {CHAIN_ID})")
    print(f"Deployer (manufacturer owner): {account.address}")
    print(f"Deployer balance: {w3.eth.get_balance(account.address)} wei")

    # Free-gas network: min-gas-price=0 on Besu, so gasPrice=0 is valid.
    contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    # Use on-chain nonce only - pending local txs with higher nonces block mining.
    nonce = w3.eth.get_transaction_count(account.address, "latest")
    gas_estimate = contract.constructor().estimate_gas({"from": account.address})
    gas_limit = gas_estimate + 100_000

    tx = contract.constructor().build_transaction(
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
    print(f"Deployment tx submitted: {tx_hash.hex()}")

    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    if receipt.status != 1:
        print(f"ERROR: Deployment reverted (status={receipt.status})", file=sys.stderr)
        sys.exit(1)

    contract_address = receipt.contractAddress
    print(f"ComponentRegistry deployed at: {contract_address}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    deployment = {
        "contract_name": "ComponentRegistry",
        "contract_address": contract_address,
        "chain_id": CHAIN_ID,
        "deployer": account.address,
        "deployed_via_rpc": MANUFACTURER_RPC,
        "transaction_hash": tx_hash.hex(),
        "abi": abi,
    }

    OUTPUT_PATH.write_text(json.dumps(deployment, indent=2), encoding="utf-8")
    print(f"Deployment artifact written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    deploy()
