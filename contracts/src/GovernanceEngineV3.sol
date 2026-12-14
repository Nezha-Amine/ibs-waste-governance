// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title GovernanceEngineV3 (consortium-administered oracle bridge)
 * @notice Same three governance channels and read interface as V1 and V2.
 *         V3 keeps the V2 checks (k-of-n attestation, nonce, freshness window,
 *         model-hash allow-list, low-s signatures, sorted distinct signers) and removes
 *         the two single points of trust that V2 left in place:
 *
 *   1. No owner key. Every administrative change (signers, signature threshold, approved
 *      models, freshness window, relayers, administrators) is a call to this contract that
 *      takes effect only after `adminThreshold` distinct administrators have approved the
 *      identical call. In the prototype the administrators are the manufacturer, recycler
 *      and regulator accounts with a 2-of-3 threshold.
 *   2. No single relayer. Any account registered as a relayer may submit. Each consortium
 *      member registers its own relayer, so one member cannot censor a submission that
 *      another member is willing to relay.
 *
 *   3. The signer key of the organization that operates the pipeline on a channel does not count
 *      towards that channel's quorum, and approvals expire when any configuration change executes.
 *
 *  It also binds the hash of the model input (e.g. the image) into the signed digest and
 *  stores it with the record, and the observation time is supplied by the data record
 *  (capture time), not read from the chain.
 *
 *  Digest (EIP-191 version 0x45 "Ethereum Signed Message" over a domain-separated hash):
 *    keccak256(abi.encode(DOMAIN_TAG, address(this), block.chainid, channel,
 *                         keccak256(componentId), payloadHash, modelHash, inputHash,
 *                         observedAt, nonce))
 */
contract GovernanceEngineV3 {
    bytes32 public constant DOMAIN_TAG = keccak256("IBS-GovernanceEngine-V3");

    address public immutable componentRegistry;

    // ---------------- consortium administration ----------------
    mapping(address => bool) public isAdmin;
    uint256 public adminCount;
    uint256 public adminThreshold;
    mapping(bytes32 => mapping(address => bool)) public approvedBy;
    mapping(bytes32 => uint256) public approvals;
    mapping(bytes32 => bool) public executed;
    /// @dev Incremented on every executed change, so approvals given under an older configuration expire.
    uint256 public configNonce;

    // ---------------- submission roles ----------------
    mapping(address => bool) public isRelayer;
    /// @dev First registered relayer; kept so ComplianceCertificate (which calls oracle()) works unchanged.
    address public oracle;

    mapping(address => bool) public isSigner;
    uint256 public signerCount;
    uint256 public threshold;

    /// @dev Signer key of the organization that operates the pipeline on each channel. Its signature
    ///      does not count towards the quorum on that channel, so the operator cannot complete a
    ///      quorum with one other signer.
    mapping(uint8 => address) public channelOperatorSigner;

    mapping(bytes32 => bool) public approvedModel;
    mapping(bytes32 => bool) public usedDigest;

    uint256 public maxAge;                        // seconds
    uint256 public constant MAX_FUTURE_SKEW = 60; // seconds of clock skew tolerated

    uint8 internal constant CH_HOTSPOT = 1;
    uint8 internal constant CH_CONTAMINATION = 2;
    uint8 internal constant CH_DISPOSITION = 3;

    struct Attestation {
        bytes32 modelHash;
        bytes32 inputHash;
        uint256 observedAt;
        uint256 nonce;
        bytes[] signatures; // sorted by signer address, ascending
    }

    struct DispositionRecord {
        string decision;
        string reason;
        bytes32 modelHash;
        bytes32 inputHash;
        uint256 observedAt;
        uint256 recordedAt;
        address relayer;
        bool exists;
    }

    mapping(bytes32 => bool) private rejected;
    mapping(bytes32 => DispositionRecord) private dispositions;

    event ERPNotification(string indexed componentId, uint256 score, uint256 timestamp,
                          bytes32 modelHash, bytes32 inputHash, uint256 observedAt);
    event BatchRejected(string indexed componentId, uint256 confidence, uint256 timestamp,
                        bytes32 modelHash, bytes32 inputHash, uint256 observedAt);
    event DispositionRecorded(string indexed componentId, string decision, uint256 timestamp,
                              bytes32 modelHash, bytes32 inputHash, uint256 observedAt);
    event AdminApproval(bytes32 indexed proposalId, address indexed admin, uint256 approvals);
    event AdminExecuted(bytes32 indexed proposalId, bytes data);
    event SignerUpdated(address signer, bool active);
    event RelayerUpdated(address relayer, bool active);
    event ModelApproval(bytes32 modelHash, bool approved);
    event ParameterChanged(string name, uint256 value);
    event ChannelOperatorSet(uint8 channel, address signer);

    constructor(
        address _componentRegistry,
        uint256 _maxAge,
        address[] memory admins,
        uint256 _adminThreshold,
        address[] memory signers,
        uint256 _threshold,
        address[] memory relayers,
        bytes32[] memory models,
        address[] memory channelOperators
    ) {
        require(_componentRegistry != address(0), "V3: zero registry address");
        componentRegistry = _componentRegistry;
        maxAge = _maxAge;
        for (uint256 i = 0; i < admins.length; i++) {
            require(admins[i] != address(0) && !isAdmin[admins[i]], "V3: bad admin");
            isAdmin[admins[i]] = true;
        }
        adminCount = admins.length;
        require(_adminThreshold >= 2 && _adminThreshold <= adminCount, "V3: admin threshold must be >= 2");
        adminThreshold = _adminThreshold;
        for (uint256 i = 0; i < signers.length; i++) _setSigner(signers[i], true);
        require(_threshold >= 1 && _threshold <= signerCount, "V3: invalid threshold");
        threshold = _threshold;
        for (uint256 i = 0; i < relayers.length; i++) _setRelayer(relayers[i], true);
        for (uint256 i = 0; i < models.length; i++) {
            approvedModel[models[i]] = true;
            emit ModelApproval(models[i], true);
        }
        require(channelOperators.length == 0 || channelOperators.length == 3, "V3: give 0 or 3 channel operators");
        for (uint256 i = 0; i < channelOperators.length; i++) {
            channelOperatorSigner[uint8(i + 1)] = channelOperators[i];
            emit ChannelOperatorSet(uint8(i + 1), channelOperators[i]);
        }
        _checkQuorumReachable();
    }

    modifier onlySelf() {
        require(msg.sender == address(this), "V3: needs consortium approval");
        _;
    }

    modifier onlyRelayer() {
        require(isRelayer[msg.sender], "V3: caller is not a relayer");
        _;
    }

    // ---------------- k-of-n administration ----------------
    /// @notice Approve an administrative call. `data` is the ABI-encoded call to one of the
    ///         onlySelf functions below; `salt` distinguishes repeated identical proposals.
    ///         The call runs once `adminThreshold` distinct administrators approved it.
    function approveAdminCall(bytes calldata data, uint256 salt) external returns (bool done) {
        require(isAdmin[msg.sender], "V3: caller is not an administrator");
        bytes32 id = keccak256(abi.encode(address(this), block.chainid, configNonce, data, salt));
        require(!approvedBy[id][msg.sender], "V3: already approved");
        approvedBy[id][msg.sender] = true;
        approvals[id] += 1;
        emit AdminApproval(id, msg.sender, approvals[id]);
        if (approvals[id] >= adminThreshold) {
            executed[id] = true;
            configNonce += 1;               // pending approvals under the old configuration expire
            emit AdminExecuted(id, data);   // emitted first; the whole transaction reverts if the call fails
            (bool ok, bytes memory ret) = address(this).call(data);
            if (!ok) {
                assembly { revert(add(ret, 32), mload(ret)) }
            }
            return true;
        }
        return false;
    }

    function setAdmin(address a, bool active) external onlySelf {
        require(a != address(0), "V3: zero admin");
        if (active && !isAdmin[a]) adminCount += 1;
        if (!active && isAdmin[a]) adminCount -= 1;
        isAdmin[a] = active;
        require(adminThreshold >= 2 && adminThreshold <= adminCount, "V3: admin threshold out of range");
    }

    function setAdminThreshold(uint256 k) external onlySelf {
        require(k >= 2 && k <= adminCount, "V3: admin threshold out of range");
        adminThreshold = k;
        emit ParameterChanged("adminThreshold", k);
    }

    function setSigner(address signer, bool active) external onlySelf {
        _setSigner(signer, active);
        require(threshold <= signerCount, "V3: threshold above signer count");
        _checkQuorumReachable();
    }

    function setThreshold(uint256 k) external onlySelf {
        require(k >= 1 && k <= signerCount, "V3: invalid threshold");
        threshold = k;
        emit ParameterChanged("threshold", k);
        _checkQuorumReachable();
    }

    function setChannelOperator(uint8 channel, address signer) external onlySelf {
        require(channel >= CH_HOTSPOT && channel <= CH_DISPOSITION, "V3: bad channel");
        channelOperatorSigner[channel] = signer;
        emit ChannelOperatorSet(channel, signer);
        _checkQuorumReachable();
    }

    /// @dev With the operator's key excluded, the remaining signers must still be able to reach k.
    function _checkQuorumReachable() internal view {
        for (uint8 c = CH_HOTSPOT; c <= CH_DISPOSITION; c++) {
            address op = channelOperatorSigner[c];
            uint256 usable = (op != address(0) && isSigner[op]) ? signerCount - 1 : signerCount;
            require(usable >= threshold, "V3: quorum unreachable without the operator");
        }
    }

    function setRelayer(address relayer, bool active) external onlySelf {
        _setRelayer(relayer, active);
    }

    function setModelApproval(bytes32 modelHash, bool approved) external onlySelf {
        approvedModel[modelHash] = approved;
        emit ModelApproval(modelHash, approved);
    }

    function setMaxAge(uint256 secondsMax) external onlySelf {
        maxAge = secondsMax;
        emit ParameterChanged("maxAge", secondsMax);
    }

    function _setSigner(address signer, bool active) internal {
        require(signer != address(0), "V3: zero signer");
        if (active && !isSigner[signer]) signerCount += 1;
        if (!active && isSigner[signer]) signerCount -= 1;
        isSigner[signer] = active;
        emit SignerUpdated(signer, active);
    }

    function _setRelayer(address relayer, bool active) internal {
        require(relayer != address(0), "V3: zero relayer");
        isRelayer[relayer] = active;
        if (active && oracle == address(0)) oracle = relayer;
        emit RelayerUpdated(relayer, active);
    }

    // ---------------- digest (also computed off-chain) ----------------
    function submissionDigest(
        uint8 channel,
        bytes32 componentIdHash,
        bytes32 payloadHash,
        bytes32 modelHash,
        bytes32 inputHash,
        uint256 observedAt,
        uint256 nonce
    ) public view returns (bytes32) {
        return keccak256(abi.encode(DOMAIN_TAG, address(this), block.chainid, channel,
                                    componentIdHash, payloadHash, modelHash, inputHash,
                                    observedAt, nonce));
    }

    function _recover(bytes32 h, bytes memory sig) internal pure returns (address) {
        require(sig.length == 65, "V3: bad signature length");
        bytes32 r; bytes32 s; uint8 v;
        assembly {
            r := mload(add(sig, 32))
            s := mload(add(sig, 64))
            v := byte(0, mload(add(sig, 96)))
        }
        if (v < 27) v += 27;
        require(v == 27 || v == 28, "V3: bad signature v");
        require(uint256(s) <= 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0,
                "V3: malleable signature");
        address a = ecrecover(h, v, r, s);
        require(a != address(0), "V3: invalid signature");
        return a;
    }

    function _verify(uint8 channel, string calldata componentId, bytes32 payloadHash,
                     bytes calldata attData) internal returns (Attestation memory att) {
        (att.modelHash, att.inputHash, att.observedAt, att.nonce, att.signatures) =
            abi.decode(attData, (bytes32, bytes32, uint256, uint256, bytes[]));
        require(approvedModel[att.modelHash], "V3: model not approved");
        require(att.observedAt <= block.timestamp + MAX_FUTURE_SKEW, "V3: observation in future");
        require(block.timestamp <= att.observedAt + maxAge, "V3: stale observation");
        bytes32 digest = submissionDigest(channel, keccak256(bytes(componentId)), payloadHash,
                                          att.modelHash, att.inputHash, att.observedAt, att.nonce);
        require(!usedDigest[digest], "V3: replayed submission");
        bytes32 ethHash = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", digest));
        address last = address(0);
        uint256 valid = 0;
        for (uint256 i = 0; i < att.signatures.length; i++) {
            address s = _recover(ethHash, att.signatures[i]);
            require(s > last, "V3: signers not unique or not sorted");
            require(isSigner[s], "V3: unknown signer");
            last = s;
            if (s != channelOperatorSigner[channel]) valid += 1;   // the operator's own key does not count
        }
        require(valid >= threshold, "V3: insufficient signatures");
        usedDigest[digest] = true;
    }

    // ---------------- governance channels ----------------
    /// @param attData abi.encode(bytes32 modelHash, bytes32 inputHash, uint256 observedAt,
    ///                           uint256 nonce, bytes[] signatures)
    function submitHotspotForecast(string calldata componentId, bool highRisk, uint256 score,
                                   bytes calldata attData) external onlyRelayer {
        Attestation memory a = _verify(CH_HOTSPOT, componentId, keccak256(abi.encode(highRisk, score)), attData);
        if (highRisk) {
            emit ERPNotification(componentId, score, block.timestamp, a.modelHash, a.inputHash, a.observedAt);
        }
    }

    function submitContaminationVerdict(string calldata componentId, bool contaminated,
                                        uint256 confidence, bytes calldata attData)
        external onlyRelayer
    {
        Attestation memory a = _verify(CH_CONTAMINATION, componentId, keccak256(abi.encode(contaminated, confidence)), attData);
        if (contaminated) {
            rejected[keccak256(bytes(componentId))] = true;
            emit BatchRejected(componentId, confidence, block.timestamp, a.modelHash, a.inputHash, a.observedAt);
        }
    }

    function submitDisposition(string calldata componentId, string calldata decision,
                               string calldata reason, bytes calldata attData)
        external onlyRelayer
    {
        Attestation memory a = _verify(CH_DISPOSITION, componentId,
            keccak256(abi.encode(keccak256(bytes(decision)), keccak256(bytes(reason)))), attData);
        DispositionRecord storage r = dispositions[keccak256(bytes(componentId))];
        require(!r.exists, "V3: disposition already recorded");
        r.decision = decision;
        r.reason = reason;
        r.modelHash = a.modelHash;
        r.inputHash = a.inputHash;
        r.observedAt = a.observedAt;
        r.recordedAt = block.timestamp;
        r.relayer = msg.sender;
        r.exists = true;
        emit DispositionRecorded(componentId, decision, block.timestamp, a.modelHash, a.inputHash, a.observedAt);
    }

    // ---------------- read interface (same as V1/V2, plus provenance) ----------------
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
        returns (bytes32 modelHash, bytes32 inputHash, uint256 observedAt, address relayer)
    {
        DispositionRecord memory r = dispositions[keccak256(bytes(componentId))];
        return (r.modelHash, r.inputHash, r.observedAt, r.relayer);
    }
}
