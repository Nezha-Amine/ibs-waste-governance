// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title GovernanceEngineV2 (hardened oracle bridge)
 * @notice Same three governance channels as GovernanceEngine (V1):
 *         hotspot forecast -> ERPNotification, contamination verdict -> BatchRejected,
 *         disposition -> DispositionRecorded. V2 adds four checks on every submission,
 *         one for each oracle failure mode identified in the paper:
 *
 *   1. Compromised oracle key -> k-of-n attestation. Each submission must carry
 *      signatures from at least `threshold` distinct registered signers over the
 *      submission digest. A single stolen key (relayer or signer) cannot write.
 *   2. Replay -> each digest (which includes a nonce) can be used once.
 *   3. Stale input -> the attestation carries the observation time; submissions older
 *      than `maxAge` seconds, or dated in the future, are rejected.
 *   4. Unversioned model provenance -> the attestation carries the hash of the model
 *      that produced the output; only owner-approved model hashes are accepted, and the
 *      hash is stored with the record and emitted in the event.
 *
 *  The read interface (oracle(), isRejected(), getDisposition()) is identical to V1 so
 *  the existing ComplianceCertificate contract works unchanged.
 *
 *  Residual trust: the owner manages signers and approved models. In a deployment the
 *  owner should itself be a multi-signature account held by the consortium.
 */
contract GovernanceEngineV2 {
    address public componentRegistry;
    address public owner;
    /// @dev Relayer that submits transactions. Kept for ComplianceCertificate compatibility.
    address public oracle;

    mapping(address => bool) public isSigner;
    uint256 public signerCount;
    uint256 public threshold;

    mapping(bytes32 => bool) public approvedModel;
    mapping(bytes32 => bool) public usedDigest;

    uint256 public maxAge;                       // seconds
    uint256 public constant MAX_FUTURE_SKEW = 60; // seconds

    uint8 internal constant CH_HOTSPOT = 1;
    uint8 internal constant CH_CONTAMINATION = 2;
    uint8 internal constant CH_DISPOSITION = 3;

    struct Attestation {
        bytes32 modelHash;
        uint256 observedAt;
        uint256 nonce;
        bytes[] signatures; // sorted by signer address, ascending (decoded from attData)
    }

    struct DispositionRecord {
        string decision;
        string reason;
        bytes32 modelHash;
        uint256 observedAt;
        uint256 recordedAt;
        bool exists;
    }

    mapping(bytes32 => bool) private rejected;
    mapping(bytes32 => DispositionRecord) private dispositions;

    event ERPNotification(string indexed componentId, uint256 score, uint256 timestamp,
                          bytes32 modelHash, uint256 observedAt);
    event BatchRejected(string indexed componentId, uint256 confidence, uint256 timestamp,
                        bytes32 modelHash, uint256 observedAt);
    event DispositionRecorded(string indexed componentId, string decision, uint256 timestamp,
                              bytes32 modelHash, uint256 observedAt);
    event SignerUpdated(address signer, bool active);
    event ModelApproval(bytes32 modelHash, bool approved);

    constructor(address _componentRegistry, uint256 _maxAge) {
        require(_componentRegistry != address(0), "V2: zero registry address");
        componentRegistry = _componentRegistry;
        owner = msg.sender;
        maxAge = _maxAge;
    }

    modifier onlyOwner() {
        require(msg.sender == owner, "V2: caller is not owner");
        _;
    }

    modifier onlyOracle() {
        require(msg.sender == oracle, "V2: caller is not oracle");
        _;
    }

    // ---------------- administration ----------------
    function setOracle(address newOracle) external onlyOwner {
        require(newOracle != address(0), "V2: zero oracle address");
        oracle = newOracle;
    }

    function setSigner(address signer, bool active) external onlyOwner {
        require(signer != address(0), "V2: zero signer");
        if (active && !isSigner[signer]) signerCount += 1;
        if (!active && isSigner[signer]) signerCount -= 1;
        isSigner[signer] = active;
        require(threshold <= signerCount, "V2: threshold above signer count");
        emit SignerUpdated(signer, active);
    }

    function setThreshold(uint256 k) external onlyOwner {
        require(k >= 1 && k <= signerCount, "V2: invalid threshold");
        threshold = k;
    }

    function setModelApproval(bytes32 modelHash, bool approved) external onlyOwner {
        approvedModel[modelHash] = approved;
        emit ModelApproval(modelHash, approved);
    }

    function setMaxAge(uint256 secondsMax) external onlyOwner {
        maxAge = secondsMax;
    }

    // ---------------- digest (also used off-chain) ----------------
    function submissionDigest(
        uint8 channel,
        bytes32 componentIdHash,
        bytes32 payloadHash,
        bytes32 modelHash,
        uint256 observedAt,
        uint256 nonce
    ) public view returns (bytes32) {
        return keccak256(abi.encode(address(this), block.chainid, channel,
                                    componentIdHash, payloadHash,
                                    modelHash, observedAt, nonce));
    }

    function _recover(bytes32 h, bytes memory sig) internal pure returns (address) {
        require(sig.length == 65, "V2: bad signature length");
        bytes32 r; bytes32 s; uint8 v;
        assembly {
            r := mload(add(sig, 32))
            s := mload(add(sig, 64))
            v := byte(0, mload(add(sig, 96)))
        }
        if (v < 27) v += 27;
        require(v == 27 || v == 28, "V2: bad signature v");
        require(uint256(s) <= 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0,
                "V2: malleable signature");
        address a = ecrecover(h, v, r, s);
        require(a != address(0), "V2: invalid signature");
        return a;
    }

    function _verify(uint8 channel, string calldata componentId, bytes32 payloadHash,
                     bytes calldata attData) internal returns (bytes32, uint256) {
        Attestation memory att;
        (att.modelHash, att.observedAt, att.nonce, att.signatures) =
            abi.decode(attData, (bytes32, uint256, uint256, bytes[]));
        require(threshold > 0, "V2: not configured");
        require(approvedModel[att.modelHash], "V2: model not approved");
        require(att.observedAt <= block.timestamp + MAX_FUTURE_SKEW, "V2: observation in future");
        require(block.timestamp <= att.observedAt + maxAge, "V2: stale observation");
        bytes32 digest = submissionDigest(channel, keccak256(bytes(componentId)), payloadHash,
                                          att.modelHash, att.observedAt, att.nonce);
        require(!usedDigest[digest], "V2: replayed submission");
        bytes32 ethHash = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", digest));
        address last = address(0);
        uint256 valid = 0;
        for (uint256 i = 0; i < att.signatures.length; i++) {
            address s = _recover(ethHash, att.signatures[i]);
            require(s > last, "V2: signers not unique or not sorted");
            require(isSigner[s], "V2: unknown signer");
            last = s;
            valid += 1;
        }
        require(valid >= threshold, "V2: insufficient signatures");
        usedDigest[digest] = true;
        return (att.modelHash, att.observedAt);
    }

    // ---------------- governance channels ----------------
    /// @param attData abi.encode(bytes32 modelHash, uint256 observedAt, uint256 nonce, bytes[] signatures)
    function submitHotspotForecast(string calldata componentId, bool highRisk, uint256 score,
                                   bytes calldata attData) external onlyOracle {
        (bytes32 mh, uint256 obs) = _verify(CH_HOTSPOT, componentId, keccak256(abi.encode(highRisk, score)), attData);
        if (highRisk) {
            emit ERPNotification(componentId, score, block.timestamp, mh, obs);
        }
    }

    function submitContaminationVerdict(string calldata componentId, bool contaminated,
                                        uint256 confidence, bytes calldata attData)
        external onlyOracle
    {
        (bytes32 mh, uint256 obs) = _verify(CH_CONTAMINATION, componentId, keccak256(abi.encode(contaminated, confidence)), attData);
        if (contaminated) {
            rejected[keccak256(bytes(componentId))] = true;
            emit BatchRejected(componentId, confidence, block.timestamp, mh, obs);
        }
    }

    function submitDisposition(string calldata componentId, string calldata decision,
                               string calldata reason, bytes calldata attData)
        external onlyOracle
    {
        (bytes32 mh, uint256 obs) = _verify(CH_DISPOSITION, componentId, _dispositionHash(decision, reason), attData);
        _storeDisposition(componentId, decision, reason, mh, obs);
    }

    function _dispositionHash(string calldata decision, string calldata reason)
        internal pure returns (bytes32)
    {
        return keccak256(abi.encode(keccak256(bytes(decision)), keccak256(bytes(reason))));
    }

    function _storeDisposition(string calldata componentId, string calldata decision,
                               string calldata reason, bytes32 modelHash, uint256 observedAt)
        internal
    {
        DispositionRecord storage r = dispositions[keccak256(bytes(componentId))];
        r.decision = decision;
        r.reason = reason;
        r.modelHash = modelHash;
        r.observedAt = observedAt;
        r.recordedAt = block.timestamp;
        r.exists = true;
        emit DispositionRecorded(componentId, decision, block.timestamp, modelHash, observedAt);
    }

    // ---------------- read interface (same as V1) ----------------
    function isRejected(string calldata componentId) external view returns (bool) {
        return rejected[keccak256(bytes(componentId))];
    }

    function getDisposition(string calldata componentId) external view
        returns (string memory decision, string memory reason, uint256 recordedAt, bool exists)
    {
        DispositionRecord memory r = dispositions[keccak256(bytes(componentId))];
        return (r.decision, r.reason, r.recordedAt, r.exists);
    }

    function getDispositionProvenance(string calldata componentId) external view
        returns (bytes32 modelHash, uint256 observedAt)
    {
        DispositionRecord memory r = dispositions[keccak256(bytes(componentId))];
        return (r.modelHash, r.observedAt);
    }
}
