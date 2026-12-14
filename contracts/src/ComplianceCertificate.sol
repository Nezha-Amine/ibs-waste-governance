// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title ComplianceCertificate
 * @author IBS Research PoC
 * @notice Issues on-chain compliance certificates from governance state.
 *
 * WHAT THIS CONTRACT DOES (plain English):
 *   After AI verdicts flow through GovernanceEngine (hotspot alert, rejection flag,
 *   disposition record), this contract assembles a formal certificate - a snapshot
 *   of the component's governance outcome with a timestamp and unique certificate ID.
 *
 * KPI 3 - CERTIFICATE GENERATION TIME:
 *   Research target: issue a certificate within 4 hours of disposition.
 *   On this local Besu network the on-chain step completes in seconds; the test
 *   script measures and prints the elapsed wall-clock time as KPI evidence.
 *
 * ACCESS:
 *   The contract owner (deployer) or the GovernanceEngine oracle may issue certificates.
 */

/// @dev Minimal interface - ComplianceCertificate reads governance state without
///      importing the full GovernanceEngine bytecode (keeps deployment lean).
interface IGovernanceEngine {
    function oracle() external view returns (address);

    function isRejected(string calldata componentId) external view returns (bool);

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
        );
}

contract ComplianceCertificate {
    // -------------------------------------------------------------------------
    // Linked contracts
    // -------------------------------------------------------------------------

    /// @dev Governance engine that holds verdict state we snapshot into certificates.
    IGovernanceEngine public governanceEngine;

    /// @dev Deployer - may issue certificates alongside the oracle.
    address public owner;

    // -------------------------------------------------------------------------
    // Certificate storage
    // -------------------------------------------------------------------------

    /**
     * @dev Immutable snapshot of a component's governance outcome at issue time.
     */
    struct Certificate {
        string componentId;
        string disposition;   // Stage C decision (empty if not yet recorded)
        string reason;        // Stage C rationale
        bool wasRejected;     // Stage B rejection flag at issue time
        uint256 issuedAt;     // Unix timestamp - start of KPI 3 measurement window
    }

    /// @dev Auto-incrementing certificate ID (starts at 1).
    uint256 public nextCertificateId;

    /// @dev certId → full certificate record.
    mapping(uint256 => Certificate) private certificates;

    // -------------------------------------------------------------------------
    // Events
    // -------------------------------------------------------------------------

    /// @notice Emitted when a new compliance certificate is minted on-chain.
    event CertificateIssued(
        string indexed componentId,
        uint256 certId,
        uint256 timestamp
    );

    // -------------------------------------------------------------------------
    // Constructor
    // -------------------------------------------------------------------------

    /**
     * @param _governanceEngine Address of the deployed GovernanceEngine contract.
     */
    constructor(address _governanceEngine) {
        require(
            _governanceEngine != address(0),
            "ComplianceCertificate: zero governance address"
        );
        governanceEngine = IGovernanceEngine(_governanceEngine);
        owner = msg.sender;
        nextCertificateId = 1;
    }

    // -------------------------------------------------------------------------
    // Modifiers
    // -------------------------------------------------------------------------

    modifier onlyOwnerOrOracle() {
        require(
            msg.sender == owner || msg.sender == governanceEngine.oracle(),
            "ComplianceCertificate: caller is not owner or oracle"
        );
        _;
    }

    // -------------------------------------------------------------------------
    // Certificate issuance
    // -------------------------------------------------------------------------

    /**
     * @notice Assemble and store a compliance certificate from governance state.
     * @param componentId Human-readable component identifier.
     * @return certId The newly assigned certificate ID (use with getCertificate).
     *
     * @dev Reads disposition + rejection flag from GovernanceEngine at call time.
     *      Certificate generation time (issuedAt) is a measured KPI - target ≤4 hours
     *      in the research framework; on this PoC network it completes in seconds.
     */
    function issueCertificate(
        string calldata componentId
    ) external onlyOwnerOrOracle returns (uint256 certId) {
        bool wasRejected = governanceEngine.isRejected(componentId);
        (string memory decision, string memory reason, , bool exists) = governanceEngine
            .getDisposition(componentId);
        // Dec 2026 revision (static analysis): refuse to certify a component without a recorded disposition.
        require(exists, "ComplianceCertificate: no disposition recorded");

        certId = nextCertificateId;
        nextCertificateId += 1;

        certificates[certId] = Certificate({
            componentId: componentId,
            disposition: decision,
            reason: reason,
            wasRejected: wasRejected,
            issuedAt: block.timestamp
        });

        emit CertificateIssued(componentId, certId, block.timestamp);
    }

    // -------------------------------------------------------------------------
    // Read functions
    // -------------------------------------------------------------------------

    /**
     * @notice Return a stored certificate by ID.
     * @param certId Certificate ID returned by issueCertificate().
     */
    function getCertificate(
        uint256 certId
    )
        external
        view
        returns (
            string memory componentId,
            string memory disposition,
            string memory reason,
            bool wasRejected,
            uint256 issuedAt
        )
    {
        Certificate memory cert = certificates[certId];
        require(cert.issuedAt != 0, "ComplianceCertificate: certificate not found");
        return (
            cert.componentId,
            cert.disposition,
            cert.reason,
            cert.wasRejected,
            cert.issuedAt
        );
    }
}
