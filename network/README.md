# IBS Besu QBFT Network

4-node permissioned [Hyperledger Besu](https://besu.hyperledger.org/) network using **QBFT** proof-of-authority consensus. Chain ID **1337**.

## Nodes (IBS consortium stakeholders)

| Node | Role | Host JSON-RPC |
|------|------|---------------|
| **bootnode** | P2P discovery entry point; QBFT validator | `http://localhost:8546` |
| **manufacturer** | Manufacturer stakeholder - submit transactions here | `http://localhost:8545` |
| **recycler** | Recycler stakeholder | `http://localhost:8548` |
| **regulator** | Regulator stakeholder - read/query from a separate port | `http://localhost:8547` |

All nodes expose `ETH`, `NET`, `QBFT`, and `WEB3` JSON-RPC namespaces.

**Besu image:** `hyperledger/besu:26.6.0` (pinned in `.env`)

## Shipped genesis and keys

This folder ships `genesis.json`, `.env` and the four validator keys in `nodes/*/key`. They are local development keys, listed with their addresses in `TEST_KEYS.md`, and the reported runs used this network. Start the network with them as shipped; do not run `generate_network.sh` for a normal start.

## Commands

Run from this directory (`network/`). Requires **Docker** and **bash** (Git Bash or WSL on Windows).

```bash
# Start all 4 nodes (shipped genesis and keys)
./start_network.sh

# Verify peers and block consensus
./check_consensus.sh

# Stop containers (chain data is preserved under nodes/*/data/)
./stop_network.sh
```

## First-time workflow

1. `./start_network.sh` - pulls the Besu image if needed and starts Docker Compose with the shipped genesis and keys
2. Wait ~30 seconds, then `./check_consensus.sh` - should print `PASS`

To start from an empty chain with the same keys, stop the network and delete `nodes/*/data/`; the next `./start_network.sh` starts a new chain from the shipped genesis.

`./generate_network.sh` is only for a full reset with new identities. It wipes node data and writes a new `genesis.json`, new `nodes/*/key` files and a new `.env`, so the validator addresses no longer match `TEST_KEYS.md`.

## P2P ports (host)

| Node | P2P port |
|------|----------|
| bootnode | 30303 |
| manufacturer | 30304 |
| recycler | 30305 |
| regulator | 30306 |

## Files

| File | Purpose |
|------|---------|
| `qbftConfigFile.json` | Input to Besu's `generate-blockchain-config` (chain ID, QBFT timing, 4 validators) |
| `generate_network.sh` | Generates genesis and keys via Besu Docker image |
| `docker-compose.yml` | Defines the 4-node network |
| `genesis.json` | Shared chain definition (shipped; rewritten by `generate_network.sh`) |
| `.env` | Bootnode enode URL and version pins (shipped; rewritten by `generate_network.sh`) |
| `nodes/*/key` | Validator keys (shipped; see `TEST_KEYS.md`; rewritten by `generate_network.sh`) |
