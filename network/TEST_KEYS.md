# Local Besu development keys

These private keys belong to a local Hyperledger Besu QBFT development
chain only (chain ID 1337, free gas / zero gas price). The network is
never connected to a public network. The keys are included so the
four-node lab chain can be restarted reproducibly. Do not use them on
any other chain, wallet, exchange or production system.

## Node validator keys (`network/nodes/*/key`)

| Role | Address | Key file |
|------|---------|----------|
| bootnode | `0x43e430c5e933c747a4e38cef23c1c2cd4bbdc690` | `nodes/bootnode/key` |
| manufacturer / deployer / oracle | `0x5a6e2cbf3ba5c85512774afabd2c44d0b8c72f01` | `nodes/manufacturer/key` |
| recycler | `0x8ca0eb232c8951db0dbcf5f47a6f114da4875be8` | `nodes/recycler/key` |
| regulator | `0xeff4f043c51ae542cfba89295e001ea70a9d284c` | `nodes/regulator/key` |

`generate_network.sh` also writes copies under `networkFiles/keys/<address>/key`; that folder is not shipped and is not tracked in git.

## Deterministic script signers

Benchmark and live-loop scripts (`scripts/v3_bench_faults.py`,
`scripts/v2_bench_faults.py`, `scripts/db_baseline.py`, and related
runners) also derive ephemeral secp256k1 keys from fixed seeds such as
`k32(b"ibs-signer-...")` and `hashlib.sha256(b"ibs-db-operator")`.
Those keys are likewise local-development only.

## Node databases

Runtime LevelDB data under `nodes/*/data/` is not shipped with this
repository. Start a fresh chain with the shipped keys and genesis with
`start_network.sh`. `generate_network.sh` is a full reset that replaces the
keys, after which the addresses no longer match this file.
