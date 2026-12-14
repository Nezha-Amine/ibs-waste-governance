// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title ComponentRegistry
 * @author IBS Research PoC
 * @notice Layer 1 "material passport" for prefabricated IBS components.
 *
 * WHAT THIS CONTRACT DOES (plain English):
 *   Every manufactured component gets a permanent on-chain identity. Think of it
 *   as a digital birth certificate: factory details, material spec, planned
 *   install slot, and who currently holds custody of the physical item.
 *
 * WHY A BLOCKCHAIN FOR THIS?
 *   Once written, records cannot be silently altered. Each status change emits
 *   an event (StatusUpdated) that forms an auditable provenance trail - exactly
 *   what regulators and recyclers need for traceability KPIs.
 *
 * CONSORTIUM MODEL:
 *   Only the contract owner (the deployer / manufacturer account) may write.
 *   Other nodes (e.g. regulator) connect to the same chain and read via
 *   getComponent() without needing write permission.
 */
contract ComponentRegistry {
    // -------------------------------------------------------------------------
    // Data structures
    // -------------------------------------------------------------------------

    /**
     * @dev Component - the on-chain material passport for one physical item.
     * @param componentId      Human-readable ID (e.g. "IBS-PANEL-2026-001").
     * @param factorySource    Manufacturing site or supplier identifier.
     * @param materialSpec     Material composition / grade specification.
     * @param componentType    Category (e.g. "facade_panel", "floor_cassette").
     * @param plannedInstallSlot Target slot in the building design.
     * @param shipmentStatus   Logistics state (e.g. "manufactured", "in_transit").
     * @param custodyHolder    Ethereum address of whoever physically holds the item.
     * @param registeredAt     Unix timestamp when the record was first created.
     * @param exists           Guard flag - true once registerComponent has run.
     */
    struct Component {
        string componentId;
        string factorySource;
        string materialSpec;
        string componentType;
        string plannedInstallSlot;
        string shipmentStatus;
        address custodyHolder;
        uint256 registeredAt;
        bool exists;
    }

    // -------------------------------------------------------------------------
    // Storage
    // -------------------------------------------------------------------------

    /// @dev Maps keccak256(componentId) → full Component record.
    ///      We hash the string ID so the mapping key is a fixed-size bytes32.
    mapping(bytes32 => Component) private components;

    /// @dev Manufacturer write authority in this consortium PoC.
    ///      Set once at deployment to msg.sender; only this address may write.
    address public owner;

    // -------------------------------------------------------------------------
    // Events (the provenance trail lives here)
    // -------------------------------------------------------------------------

    /// @notice Emitted when a new component identity is created at manufacture.
    event ComponentRegistered(
        string indexed componentId,
        string factorySource,
        string componentType,
        address custodyHolder,
        uint256 registeredAt
    );

    /// @notice Emitted on every custody / shipment update - this IS the audit log.
    event StatusUpdated(
        string indexed componentId,
        string newStatus,
        address newCustodyHolder,
        uint256 updatedAt
    );

    // -------------------------------------------------------------------------
    // Constructor
    // -------------------------------------------------------------------------

    /**
     * @notice Deploy the registry and assign write authority to the manufacturer.
     * @dev In production the owner would be a multisig or consortium governance
     *      contract; here we use a single pre-funded validator key for simplicity.
     */
    constructor() {
        owner = msg.sender;
    }

    // -------------------------------------------------------------------------
    // Modifiers
    // -------------------------------------------------------------------------

    /**
     * @dev Restricts write functions to the manufacturer (contract owner).
     *      Regulators and recyclers use read-only RPC calls - they never pass
     *      this check, which is intentional for permissioned traceability.
     */
    modifier onlyOwner() {
        require(msg.sender == owner, "ComponentRegistry: caller is not owner");
        _;
    }

    // -------------------------------------------------------------------------
    // Write functions
    // -------------------------------------------------------------------------

    /**
     * @notice Register a new component at the point of manufacture.
     * @param componentId        Unique identifier for this physical item.
     * @param factorySource      Where it was made.
     * @param materialSpec       Material specification string.
     * @param componentType      Component category.
     * @param plannedInstallSlot Planned position in the building.
     * @param shipmentStatus     Initial logistics status.
     * @param custodyHolder      Address of the initial custodian.
     */
    function registerComponent(
        string calldata componentId,
        string calldata factorySource,
        string calldata materialSpec,
        string calldata componentType,
        string calldata plannedInstallSlot,
        string calldata shipmentStatus,
        address custodyHolder
    ) external onlyOwner {
        bytes32 idHash = keccak256(bytes(componentId));

        // Solidity has no built-in "mapping contains key" - we use the exists flag.
        require(!components[idHash].exists, "ComponentRegistry: already registered");

        components[idHash] = Component({
            componentId: componentId,
            factorySource: factorySource,
            materialSpec: materialSpec,
            componentType: componentType,
            plannedInstallSlot: plannedInstallSlot,
            shipmentStatus: shipmentStatus,
            custodyHolder: custodyHolder,
            registeredAt: block.timestamp,
            exists: true
        });

        emit ComponentRegistered(
            componentId,
            factorySource,
            componentType,
            custodyHolder,
            block.timestamp
        );
    }

    /**
     * @notice Update shipment status and custody holder (provenance step).
     * @param componentId      ID of the component to update.
     * @param newStatus        New shipment / lifecycle status string.
     * @param newCustodyHolder Address of the new physical custodian.
     */
    function updateStatus(
        string calldata componentId,
        string calldata newStatus,
        address newCustodyHolder
    ) external onlyOwner {
        bytes32 idHash = keccak256(bytes(componentId));

        require(components[idHash].exists, "ComponentRegistry: not found");

        components[idHash].shipmentStatus = newStatus;
        components[idHash].custodyHolder = newCustodyHolder;

        emit StatusUpdated(componentId, newStatus, newCustodyHolder, block.timestamp);
    }

    // -------------------------------------------------------------------------
    // Read functions
    // -------------------------------------------------------------------------

    /**
     * @notice Return the full component record (callable by any node / account).
     * @param componentId The human-readable component identifier.
     * @return The complete Component struct stored on-chain.
     */
    function getComponent(
        string calldata componentId
    ) external view returns (Component memory) {
        bytes32 idHash = keccak256(bytes(componentId));

        require(components[idHash].exists, "ComponentRegistry: not found");

        return components[idHash];
    }
}
