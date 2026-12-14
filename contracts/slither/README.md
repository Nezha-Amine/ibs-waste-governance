# Slither reports

Slither 0.10.3 (94 detectors), solc 0.8.20, one JSON report per contract.

| Contract | Report | High | Medium | Low | Informational | Optimization |
|---|---|---|---|---|---|---|
| ComponentRegistry | `slither_ComponentRegistry.json` | 0 | 0 | 3 | 1 | 1 |
| GovernanceEngine (V1) | `slither_GovernanceEngine.json` | 0 | 0 | 1 | 1 | 2 |
| GovernanceEngineV2 (V2) | `slither_GovernanceEngineV2.json` | 0 | 1 (uninitialized-local) | 4 | 2 | 2 |
| GovernanceEngineV3 (V3, before one disposition per component) | `slither_GovernanceEngineV3.json` | 0 | 0 | 1 | 7 | 0 |
| GovernanceEngineV3 (V3, released source) | `slither_GovernanceEngineV3_v3os.json` | 0 | 0 | 2 | 7 | 0 |
| ComplianceCertificate (released source) | `slither_ComplianceCertificate.json` | 0 | 1 (unused-return) | 1 | 1 | 2 |
| ComplianceCertificate (before case A24) | `slither_ComplianceCertificate_before_A24.json` | 0 | 1 (unused-return) | 1 | 1 | 2 |

Notes:
- ComplianceCertificate. Before the fix added as case A24 (paper, Section VI-G), `issueCertificate` ignored the `exists` flag returned by `getDisposition`, so a certificate could be issued for a component without a recorded decision. The released source checks it (`require(exists, "ComplianceCertificate: no disposition recorded")`). Slither still reports unused-return on the released source because the `recordedAt` field of the same call is not used, which does not affect what the certificate certifies.
- GovernanceEngineV3. Both Low findings are of the block-timestamp type: the freshness check in `_verify` needs the block time, and `submitDisposition` is listed because its one-disposition check reads a record that includes a timestamp; neither compares a timestamp in an unsafe way.
- ComponentRegistry compiles only with `--via-ir` under these settings.

To reproduce (from the repository root), with solc 0.8.20:

    slither contracts/src/<Contract>.sol --solc-args "--optimize --optimize-runs 200 --evm-version berlin" --json <out>.json

Add `--via-ir` to `--solc-args` for ComponentRegistry. The two reports for the released sources (`slither_ComplianceCertificate.json`, `slither_GovernanceEngineV3_v3os.json`) were produced this way from the files in `contracts/src/`.
