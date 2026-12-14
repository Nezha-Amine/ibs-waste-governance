// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title GovernanceEngine
 * @author IBS Research PoC
 * @notice Layer 3 governance executor - turns off-chain AI verdicts into on-chain actions.
 *
 * WHAT THIS CONTRACT DOES (plain English):
 *   AI models (Stages A, B, C) run off-chain and produce "verdicts" - predictions and
 *   recommendations. A trusted "oracle" account submits those verdicts here. This
 *   contract is the active executor: it emits ERP alerts, rejects contaminated batches,
 *   and records disposition decisions for the audit trail.
 *
 * THE ORACLE MODEL:
 *   The oracle is the bridge between the Python AI pipeline and the blockchain.
 *   Only the oracle may submit verdicts. In production you would use a dedicated
 *   oracle key (or a decentralised oracle network). Here we use a single trusted key.
 *
 *   SECURITY NOTE (known limitation):
 *   If the oracle key is compromised, an attacker could submit false verdicts.
 *   Real deployments mitigate this with multi-signature oracles, stake-and-slash
 *   economics, or on-chain verification of model outputs. This PoC trusts the oracle
 *   by design - document this as a limitation in any research write-up.
 *
 * COMPONENT IDs:
 *   We accept plain human-readable strings (e.g. "IBS-PANEL-2026-001") for readability
 *   in this PoC. Production systems would hash IDs to bytes32 for lower gas costs.
 */
contract GovernanceEngine {
    // -------------------------------------------------------------------------
    // Linked contracts
    // -------------------------------------------------------------------------

    /// @dev Address of the deployed ComponentRegistry (material passport).
    ///      Stored so future versions can read or annotate component records.
    address public componentRegistry;

    // -------------------------------------------------------------------------
    // Access control
    // -------------------------------------------------------------------------

    /// @dev Contract deployer - may change the oracle address.
    address public owner;

    /**
     * @dev The only account allowed to submit AI verdicts on-chain.
     *      Represents the trusted off-chain AI pipeline bridge.
     */
    address public oracle;

    // -------------------------------------------------------------------------
    // Governance state (keyed by keccak256(componentId) for gas efficiency)
    // -------------------------------------------------------------------------

    /// @dev True when Stage B contamination verdict rejected this component's batch.
    mapping(bytes32 => bool) private rejected;

    /**
     * @dev Stage C disposition record stored for audit and certificate generation.
     */
    struct DispositionRecord {
        string decision;   // e.g. "RECYCLE", "REUSE", "DISPOSE"
        string reason;     // Human-readable explanation from Stage C
        uint256 recordedAt;
        bool exists;
    }

    mapping(bytes32 => DispositionRecord) private dispositions;

    // -------------------------------------------------------------------------
    // Events - the closed-loop governance trail
    // -------------------------------------------------------------------------

    /// @notice Stage A: high-risk waste hotspot → notify ERP system.
    event ERPNotification(
        string indexed componentId,
        uint256 score,
        uint256 timestamp
    );

    /// @notice Stage B: contaminated batch → custody transfer rejected.
    event BatchRejected(
        string indexed componentId,
        uint256 confidence,
        uint256 timestamp
    );

    /// @notice Stage C: disposition decision recorded for compliance audit.
    event DispositionRecorded(
        string indexed componentId,
        string decision,
        uint256 timestamp
    );

    // -------------------------------------------------------------------------
    // Constructor
    // -------------------------------------------------------------------------

    /**
     * @param _componentRegistry Address of the deployed ComponentRegistry contract.
     */
    constructor(address _componentRegistry) {
        require(
            _componentRegistry != address(0),
            "GovernanceEngine: zero registry address"
        );
        componentRegistry = _componentRegistry;
        owner = msg.sender;
        // Oracle is set separately via setOracle() after deployment.
    }

    // -------------------------------------------------------------------------
    // Modifiers
    // -------------------------------------------------------------------------

    modifier onlyOwner() {
        require(msg.sender == owner, "GovernanceEngine: caller is not owner");
        _;
    }

    /**
     * @dev Every verdict-submission function uses this guard.
     *      Non-oracle accounts always revert - tested in test_governance.py.
     */
    modifier onlyOracle() {
        require(msg.sender == oracle, "GovernanceEngine: caller is not oracle");
        _;
    }

    // -------------------------------------------------------------------------
    // Owner administration
    // -------------------------------------------------------------------------

    /**
     * @notice Assign (or rotate) the oracle address.
     * @param newOracle The account that may submit AI verdicts.
     */
    function setOracle(address newOracle) external onlyOwner {
        require(newOracle != address(0), "GovernanceEngine: zero oracle address");
        oracle = newOracle;
    }

    // -------------------------------------------------------------------------
    // Oracle verdict submissions (Stages A, B, C)
    // -------------------------------------------------------------------------

    /**
     * @notice Stage A - submit a waste-hotspot forecast from the AI model.
     * @dev If highRisk is true, emit ERPNotification so downstream ERP can act.
     * @param componentId Human-readable component identifier.
     * @param highRisk    True when the forecast flags elevated waste risk.
     * @param score       Model risk score (0-100 scale in this PoC).
     */
    function submitHotspotForecast(
        string calldata componentId,
        bool highRisk,
        uint256 score
    ) external onlyOracle {
        if (highRisk) {
            emit ERPNotification(componentId, score, block.timestamp);
        }
    }

    /**
     * @notice Submit a contamination verdict from an authorized quality-control source.
     * @dev Separate governance channel from Stage B material detection. If contaminated
     *      is true, mark the batch as REJECTED and emit BatchRejected. Stage B classifies
     *      material only and does not diagnose contamination.
     * @param componentId  Component tied to the batch under inspection.
     * @param contaminated True when an external QC verdict reports contamination.
     * @param confidence   Verdict confidence (0-100 scale in this PoC).
     */
    function submitContaminationVerdict(
        string calldata componentId,
        bool contaminated,
        uint256 confidence
    ) external onlyOracle {
        bytes32 idHash = keccak256(bytes(componentId));

        if (contaminated) {
            rejected[idHash] = true;
            emit BatchRejected(componentId, confidence, block.timestamp);
        }
    }

    /**
     * @notice Stage C - record the disposition decision on-chain.
     * @param componentId Human-readable component identifier.
     * @param decision    Disposition label (e.g. "RECYCLE", "REUSE", "DISPOSE").
     * @param reason      Human-readable rationale from the disposition engine.
     */
    function submitDisposition(
        string calldata componentId,
        string calldata decision,
        string calldata reason
    ) external onlyOracle {
        bytes32 idHash = keccak256(bytes(componentId));

        dispositions[idHash] = DispositionRecord({
            decision: decision,
            reason: reason,
            recordedAt: block.timestamp,
            exists: true
        });

        emit DispositionRecorded(componentId, decision, block.timestamp);
    }

    // -------------------------------------------------------------------------
    // Read functions (used by ComplianceCertificate and off-chain auditors)
    // -------------------------------------------------------------------------

    /**
     * @notice Check whether Stage B rejected this component's batch.
     * @param componentId Human-readable component identifier.
     * @return True if a contamination verdict marked this component rejected.
     */
    function isRejected(string calldata componentId) external view returns (bool) {
        return rejected[keccak256(bytes(componentId))];
    }

    /**
     * @notice Return the stored Stage C disposition for a component.
     * @param componentId Human-readable component identifier.
     */
    function getDisposition(
        string calldata componentId
    )
        external
        view
        returns (
            string memory decision,
            string memory reason,
            uint256 recordedAt,
            bool exists
        )
    {
        DispositionRecord memory record = dispositions[keccak256(bytes(componentId))];
        return (record.decision, record.reason, record.recordedAt, record.exists);
    }
}
