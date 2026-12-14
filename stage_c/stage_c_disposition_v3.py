#!/usr/bin/env python3
"""
stage_c_disposition.py — Stage C waste-disposition decision engine.

This module implements a transparent rules-plus-confidence hybrid for deciding
whether a construction component should be REUSED, RECYCLED, or DISPOSED.
It is deliberately NOT a trained ML model: there is no disposition-labeled
dataset. Instead, auditable rules combine:

  - Stage B vision output (material type + detector confidence)
  - Physical condition assessment
  - Material recovery economics (EPA-calibrated lookup table)
  - On-chain provenance from ComponentRegistry (shipment status, age, type)

Every decision returns a plain-language reason string for audit trails.

USAGE (import):
    from stage_c_disposition import decide_disposition, lookup_recovery_value

    result = decide_disposition(
        material="steel",
        condition_score=0.92,
        stage_b_confidence=0.81,
        recovery_value_score=lookup_recovery_value("steel"),
        provenance={"shipmentStatus": "manufactured", "componentType": "beam", "age_days": 14},
    )
    # -> {"decision": "REUSE", "reason": "...", "confidence": 0.78}
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Calibrated material recovery values (0.0–1.0)
# ---------------------------------------------------------------------------
# Derived from US EPA 2018 Construction & Demolition (C&D) materials recovery
# data, aligned with the project's Layer 2a calibration sources. Higher scores
# mean the material stream is more economically and technically recoverable
# when direct component reuse is not possible.
#
# Source: US EPA, "Advancing Sustainable Materials Management: 2018 Fact Sheet
#         Assessing Trends in Materials Generation, Recycling, Composting,
#         Combustion with Energy Recovery, and Landfilling in the United States"
#         (EPA530-F-20-034, December 2020) — C&D recovery rates by material.
# ---------------------------------------------------------------------------

RECOVERY_VALUE: dict[str, float] = {
    "steel": 0.88,
    "concrete": 0.73,
    "brick": 0.70,
    "tile": 0.65,
    "stone": 0.60,
    "wood": 0.42,
    "gypsum": 0.22,
    "foam": 0.15,
    "plastic": 0.20,
    "pipes": 0.35,
    "general": 0.10,
}

# Default for unknown or misspelled material labels — conservative (low recovery).
UNKNOWN_MATERIAL_RECOVERY: float = 0.08

# ---------------------------------------------------------------------------
# Decision thresholds (tuned via test_stage_c.py against literature targets)
# ---------------------------------------------------------------------------

# Stage B guard: below this, material detection is too uncertain for automation.
STAGE_B_CONFIDENCE_THRESHOLD: float = 0.55

# REUSE: good physical condition plus supportive on-chain context.
# Tuned against validation_report.json targets (~78.7% reuse on confident items).
REUSE_CONDITION_MIN: float = 0.58
PROVENANCE_REUSE_MIN: float = 0.40

# RECYCLE: unfit for reuse but high-recovery material stream (steel, concrete…).
RECYCLE_RECOVERY_MIN: float = 0.55
RECYCLE_CONDITION_MIN: float = 0.15

# DISPOSE: genuinely poor condition on low-recovery materials only.
DISPOSE_CONDITION_MAX: float = 0.32
DISPOSE_RECOVERY_MAX: float = 0.22

# Materials whose elements can be reused as units. Foam, plastic and mixed general waste
# fragments are never sent to reuse (reviewer comment, Dec 2026 revision).
REUSE_ELIGIBLE = frozenset({"steel", "concrete", "brick", "tile", "stone", "wood", "gypsum", "pipes"})

# Shipment statuses that strongly favour direct reuse (surplus / unused stock).
_REUSE_FAVOURABLE_STATUSES = frozenset(
    {"manufactured", "surplus", "unused", "in_storage", "stored"}
)
# Statuses that block reuse regardless of visual condition (checked in rule 1 through the
# provenance score and explicitly in rule 4, revision of Dec 2026).
_REUSE_BLOCKING_STATUSES = frozenset(
    {"demolished", "contaminated", "hazardous", "water_damaged"}
)


def lookup_recovery_value(material: str) -> float:
    """
    Return the calibrated recovery score for a material label.

    Material names are normalised to lowercase before lookup. Unknown labels
    receive UNKNOWN_MATERIAL_RECOVERY (conservative default) so disposition
    errs toward DISPOSE rather than optimistic recycling.
    """
    key = (material or "").strip().lower()
    return RECOVERY_VALUE.get(key, UNKNOWN_MATERIAL_RECOVERY)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _provenance_reuse_score(provenance: dict) -> float:
    """
    Score how much on-chain provenance supports direct component REUSE (0–1).

    Considers shipmentStatus (e.g. manufactured surplus), component age, and
    whether the component type is typically reusable as a unit.
    """
    score = 0.45  # neutral baseline when provenance is sparse

    shipment = str(provenance.get("shipmentStatus", "")).strip().lower()
    if shipment in _REUSE_FAVOURABLE_STATUSES:
        score += 0.32
    elif shipment in ("installed", "in_service", "on_site"):
        score += 0.08  # may still be reusable after careful deconstruction
    elif shipment in _REUSE_BLOCKING_STATUSES:
        score -= 0.45

    age_days = provenance.get("age_days")
    if age_days is not None:
        if age_days < 30:
            score += 0.12  # fresh surplus stock
        elif age_days < 180:
            score += 0.04
        elif age_days > 365 * 15:
            score -= 0.10  # end-of-life building stock

    component_type = str(provenance.get("componentType", "")).strip().lower()
    if component_type in (
        "facade_panel",
        "floor_cassette",
        "structural_beam",
        "wall_panel",
        "precast_slab",
    ):
        score += 0.06

    return _clamp(score)


def _decision_confidence(
    stage_b_confidence: float,
    primary_signal: float,
    threshold: float,
    *,
    higher_is_better: bool = True,
) -> float:
    """
    Combine Stage B confidence with how clearly a rule threshold was met.

    primary_signal is the driving score for the branch (e.g. condition_score).
    Margin beyond the threshold increases confidence; falling short reduces it.
    """
    if higher_is_better:
        margin = primary_signal - threshold
    else:
        margin = threshold - primary_signal

    # Normalise margin: 0.15 beyond threshold ≈ full rule certainty contribution.
    rule_certainty = _clamp(0.55 + margin * 2.5)
    # Stage B and rule certainty are equally weighted for the final score.
    return round(_clamp(0.5 * stage_b_confidence + 0.5 * rule_certainty), 3)


def decide_disposition(
    material: str,
    condition_score: float,
    stage_b_confidence: float,
    recovery_value_score: float,
    provenance: dict,
) -> dict:
    """
    Decide waste disposition for one construction component.

    Parameters
    ----------
    material : str
        Detected material type from Stage B (e.g. "concrete", "steel", "wood").
    condition_score : float
        Physical condition 0.0–1.0 (1.0 = pristine, 0.0 = destroyed/contaminated).
    stage_b_confidence : float
        Stage B vision detector confidence for this material classification.
    recovery_value_score : float
        Economic/material recoverability 0.0–1.0 (use lookup_recovery_value()).
    provenance : dict
        On-chain context from ComponentRegistry, e.g.
        {"shipmentStatus": "manufactured", "componentType": "facade_panel",
         "age_days": 12}.

    Returns
    -------
    dict
        {"decision": "REUSE"|"RECYCLE"|"DISPOSE"|"MANUAL_REVIEW",
         "reason": "<plain-language explanation>",
         "confidence": <float 0.0–1.0>}
    """
    material_label = (material or "general").strip().lower() or "general"
    condition_score = _clamp(float(condition_score))
    stage_b_confidence = _clamp(float(stage_b_confidence))
    recovery_value_score = _clamp(float(recovery_value_score))
    provenance = provenance or {}

    # ------------------------------------------------------------------
    # Rule 0 — Low Stage B confidence guard (human-in-the-loop governance).
    # Stage B is known to be weak on visually variable materials (pipes,
    # plastic). Uncertain detections must not auto-commit disposition.
    # ------------------------------------------------------------------
    if stage_b_confidence < STAGE_B_CONFIDENCE_THRESHOLD:
        return {
            "decision": "MANUAL_REVIEW",
            "reason": (
                f"Stage B material detector confidence ({stage_b_confidence:.2f}) "
                f"is below the automation threshold ({STAGE_B_CONFIDENCE_THRESHOLD:.2f}) "
                f"for detected material '{material_label}'. Human review is required "
                f"before committing a disposition to the audit trail."
            ),
            "confidence": round(stage_b_confidence, 3),
        }

    provenance_reuse = _provenance_reuse_score(provenance)
    shipment = provenance.get("shipmentStatus", "unknown")

    # ------------------------------------------------------------------
    # Rule 1 — REUSE (highest-value circular outcome).
    # Requires excellent physical condition AND provenance that supports
    # direct reuse (e.g. manufactured surplus, not contaminated scrap).
    # ------------------------------------------------------------------
    if (
        material_label in REUSE_ELIGIBLE
        and condition_score >= REUSE_CONDITION_MIN
        and provenance_reuse >= PROVENANCE_REUSE_MIN
    ):
        confidence = _decision_confidence(
            stage_b_confidence,
            min(condition_score, provenance_reuse),
            REUSE_CONDITION_MIN,
        )
        return {
            "decision": "REUSE",
            "reason": (
                f"Component is in good physical condition (score {condition_score:.2f}) "
                f"and on-chain provenance supports direct reuse "
                f"(shipmentStatus='{shipment}', provenance reuse score {provenance_reuse:.2f}). "
                f"Reusing the '{material_label}' unit avoids processing energy and preserves "
                f"embodied carbon — the preferred circular outcome."
            ),
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Rule 2 — RECYCLE.
    # Component is too damaged or contextually unsuitable for reuse, but the
    # material stream has sufficient recovery value to justify recycling.
    # ------------------------------------------------------------------
    if (
        recovery_value_score >= RECYCLE_RECOVERY_MIN
        and condition_score >= RECYCLE_CONDITION_MIN
    ):
        confidence = _decision_confidence(
            stage_b_confidence,
            recovery_value_score,
            RECYCLE_RECOVERY_MIN,
        )
        return {
            "decision": "RECYCLE",
            "reason": (
                f"Component condition ({condition_score:.2f}) or provenance "
                f"(shipmentStatus='{shipment}', reuse score {provenance_reuse:.2f}) "
                f"rules out direct reuse, but '{material_label}' has strong material "
                f"recovery potential (recovery value {recovery_value_score:.2f}). "
                f"Route to appropriate C&D recycling stream."
            ),
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Rule 3 — DISPOSE.
    # Poor physical condition combined with low recovery economics — landfill
    # or approved waste treatment is the defensible outcome.
    # ------------------------------------------------------------------
    if (
        condition_score <= DISPOSE_CONDITION_MAX
        and recovery_value_score <= DISPOSE_RECOVERY_MAX
    ):
        confidence = _decision_confidence(
            stage_b_confidence,
            DISPOSE_CONDITION_MAX - condition_score,
            0.0,
        )
        return {
            "decision": "DISPOSE",
            "reason": (
                f"Component is in poor condition ({condition_score:.2f}) and "
                f"'{material_label}' has low material recovery value "
                f"({recovery_value_score:.2f}). Recycling is not economically or "
                f"environmentally justified; approved disposal is recommended."
            ),
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    # Rule 4 — Borderline fallback (moderate condition, mid-tier recovery).
    # Prefer REUSE when condition is still serviceable; otherwise RECYCLE only
    # for genuinely high-recovery streams; everything else defaults to DISPOSE.
    # ------------------------------------------------------------------
    if (
        material_label in REUSE_ELIGIBLE
        and condition_score >= REUSE_CONDITION_MIN
        and str(shipment).strip().lower() not in _REUSE_BLOCKING_STATUSES
    ):
        confidence = _decision_confidence(
            stage_b_confidence,
            condition_score,
            REUSE_CONDITION_MIN,
        )
        return {
            "decision": "REUSE",
            "reason": (
                f"Borderline provenance (shipmentStatus='{shipment}', reuse score "
                f"{provenance_reuse:.2f}) but physical condition ({condition_score:.2f}) "
                f"is still serviceable. Prefer direct reuse of this '{material_label}' "
                f"component after a brief on-site inspection."
            ),
            "confidence": confidence,
        }

    if (
        recovery_value_score >= RECYCLE_RECOVERY_MIN
        and condition_score >= RECYCLE_CONDITION_MIN
    ):
        confidence = _decision_confidence(
            stage_b_confidence,
            recovery_value_score,
            RECYCLE_RECOVERY_MIN,
        )
        return {
            "decision": "RECYCLE",
            "reason": (
                f"Borderline case: condition ({condition_score:.2f}) prevents reuse, "
                f"but '{material_label}' recovery value ({recovery_value_score:.2f}) "
                f"still favours material recovery over disposal."
            ),
            "confidence": confidence,
        }

    confidence = _decision_confidence(
        stage_b_confidence,
        condition_score,
        DISPOSE_CONDITION_MAX,
        higher_is_better=False,
    )
    return {
        "decision": "DISPOSE",
        "reason": (
            f"Borderline case: '{material_label}' recovery value ({recovery_value_score:.2f}) "
            f"is too low to justify recycling given condition ({condition_score:.2f}) "
            f"and provenance (shipmentStatus='{shipment}'). Approved disposal recommended."
        ),
        "confidence": confidence,
    }
