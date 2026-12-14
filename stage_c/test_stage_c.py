#!/usr/bin/env python3
"""
test_stage_c.py - Historical calibration script for an early version of Stage C.

Kept for transparency: it was used to adjust the early thresholds by hand toward
the split of the semi-synthetic Stage A dataset. The current rules (with the
reuse-eligibility and blocking checks) do not reproduce this split, and the
paper treats the thresholds as declared defaults (Supplementary Section S3).

Generates ~200 synthetic components (fixed seed), runs decide_disposition() on
each, and checks that the confident-decision distribution (excluding
MANUAL_REVIEW) is in the neighbourhood of literature-calibrated targets:

    REUSE   ~78.7%
    RECYCLE ~14.4%
    DISPOSE ~ 6.8%

Targets are from stage_a/outputs/validation/validation_report.json (Malaysian IBS
site studies: Lachimpadi 2012, Maniam 2018).

USAGE (from the repository root):
    python scripts/test_stage_c.py [--out PATH] [--force]

Writes: outputs/stage_c_validation.json (refuses to overwrite it unless --force is given)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

# Allow import when run as `python scripts/test_stage_c.py` from the repository root.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage_c_disposition import (  # noqa: E402
    RECOVERY_VALUE,
    STAGE_B_CONFIDENCE_THRESHOLD,
    decide_disposition,
    lookup_recovery_value,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

POC_ROOT = SCRIPT_DIR.parent
OUTPUT_PATH = POC_ROOT / "outputs" / "stage_c_validation.json"

RANDOM_SEED = 42
N_COMPONENTS = 200

# Literature-calibrated targets (validation_report.json synthetic_stats).
TARGET_REUSE_PCT = 78.7
TARGET_RECYCLE_PCT = 14.4
TARGET_DISPOSE_PCT = 6.8

MATERIALS = list(RECOVERY_VALUE.keys())

SHIPMENT_STATUSES = [
    "manufactured",
    "surplus",
    "in_storage",
    "installed",
    "on_site",
    "demolished",
    "contaminated",
]

COMPONENT_TYPES = [
    "facade_panel",
    "floor_cassette",
    "structural_beam",
    "wall_panel",
    "connection_hardware",
    "pipe_run",
    "insulation_batt",
]


def generate_synthetic_components(n: int, seed: int) -> list[dict]:
    """
    Build a reproducible synthetic cohort spanning all material types.

    Condition and Stage B confidence are varied to exercise every decision
    branch, including deliberate low-confidence cases for MANUAL_REVIEW.
    """
    rng = random.Random(seed)
    components: list[dict] = []

    for i in range(n):
        material = MATERIALS[i % len(MATERIALS)]

        # Skew condition high - IBS sites reuse most stock (Lachimpadi ~88% reuse).
        condition_score = round(rng.betavariate(5.0, 1.8), 3)

        # ~17% of items get low Stage B confidence (pipes/plastic weakness).
        if rng.random() < 0.17:
            stage_b_confidence = round(rng.uniform(0.25, STAGE_B_CONFIDENCE_THRESHOLD - 0.01), 3)
        else:
            stage_b_confidence = round(rng.uniform(STAGE_B_CONFIDENCE_THRESHOLD + 0.02, 0.98), 3)

        # Weight provenance toward surplus/manufactured stock (typical IBS flow).
        if rng.random() < 0.72:
            shipment_status = rng.choice(["manufactured", "surplus", "in_storage", "unused"])
        else:
            shipment_status = rng.choice(SHIPMENT_STATUSES)

        provenance = {
            "shipmentStatus": shipment_status,
            "componentType": rng.choice(COMPONENT_TYPES),
            "age_days": rng.randint(5, 6000),
        }

        components.append(
            {
                "id": f"SYNTH-{i + 1:04d}",
                "material": material,
                "condition_score": condition_score,
                "stage_b_confidence": stage_b_confidence,
                "recovery_value_score": lookup_recovery_value(material),
                "provenance": provenance,
            }
        )

    return components


def compute_distribution(decisions: list[str]) -> dict[str, float]:
    """Return percentage breakdown for each decision label."""
    total = len(decisions)
    counts = Counter(decisions)
    return {label: round(100.0 * counts.get(label, 0) / total, 1) for label in counts}


def compute_confident_distribution(results: list[dict]) -> dict[str, float]:
    """Distribution among non-MANUAL_REVIEW decisions only."""
    confident = [r["decision"] for r in results if r["decision"] != "MANUAL_REVIEW"]
    if not confident:
        return {}
    return compute_distribution(confident)


def pct_delta(actual: float, target: float) -> float:
    return round(actual - target, 1)


def main() -> None:
    global OUTPUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output JSON path (default outputs/stage_c_validation.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()
    if args.out:
        OUTPUT_PATH = Path(args.out).resolve()
    # refuse to replace an existing output file unless --force is given
    if OUTPUT_PATH.exists() and not args.force:
        sys.exit(f"ERROR: {OUTPUT_PATH} already exists; refusing to overwrite (use --force, or --out for a new path)")
    print("=" * 70)
    print("Stage C disposition - calibration validation gate")
    print("=" * 70)
    print(f"Synthetic cohort : {N_COMPONENTS} components (seed={RANDOM_SEED})")
    print(f"Stage B threshold: {STAGE_B_CONFIDENCE_THRESHOLD}")
    print()

    components = generate_synthetic_components(N_COMPONENTS, RANDOM_SEED)
    results: list[dict] = []

    for comp in components:
        outcome = decide_disposition(
            material=comp["material"],
            condition_score=comp["condition_score"],
            stage_b_confidence=comp["stage_b_confidence"],
            recovery_value_score=comp["recovery_value_score"],
            provenance=comp["provenance"],
        )
        results.append({**comp, **outcome})

    # Full distribution (includes MANUAL_REVIEW).
    all_decisions = [r["decision"] for r in results]
    full_dist = compute_distribution(all_decisions)

    # Confident-only distribution (validation target).
    confident_dist = compute_confident_distribution(results)
    confident_n = sum(1 for r in results if r["decision"] != "MANUAL_REVIEW")
    manual_n = sum(1 for r in results if r["decision"] == "MANUAL_REVIEW")

    print("--- Full distribution (all components) ---")
    for label in ("REUSE", "RECYCLE", "DISPOSE", "MANUAL_REVIEW"):
        if label in full_dist:
            print(f"  {label:14s}: {full_dist[label]:5.1f}%")
    print()

    print("--- Confident-decision distribution (excludes MANUAL_REVIEW) ---")
    print(f"  Confident n={confident_n}, MANUAL_REVIEW n={manual_n}")
    for label in ("REUSE", "RECYCLE", "DISPOSE"):
        pct = confident_dist.get(label, 0.0)
        print(f"  {label:14s}: {pct:5.1f}%")
    print()

    print("--- vs. literature targets (validation_report.json) ---")
    reuse_actual = confident_dist.get("REUSE", 0.0)
    recycle_actual = confident_dist.get("RECYCLE", 0.0)
    dispose_actual = confident_dist.get("DISPOSE", 0.0)

    comparisons = [
        ("REUSE", reuse_actual, TARGET_REUSE_PCT),
        ("RECYCLE", recycle_actual, TARGET_RECYCLE_PCT),
        ("DISPOSE", dispose_actual, TARGET_DISPOSE_PCT),
    ]
    for label, actual, target in comparisons:
        delta = pct_delta(actual, target)
        sign = "+" if delta >= 0 else ""
        print(f"  {label:8s}  actual={actual:5.1f}%  target={target:5.1f}%  delta={sign}{delta:.1f}pp")

    print()

    # Example decisions for auditability review.
    print("--- Example decisions (auditability sample) ---")
    examples: list[dict] = []

    # One example per decision type where possible.
    for decision_label in ("REUSE", "RECYCLE", "DISPOSE", "MANUAL_REVIEW"):
        match = next((r for r in results if r["decision"] == decision_label), None)
        if match:
            examples.append(match)
            print(f"\n  [{match['decision']}] {match['id']} - {match['material']}")
            print(f"    condition={match['condition_score']}, "
                  f"stage_b={match['stage_b_confidence']}, "
                  f"recovery={match['recovery_value_score']}")
            print(f"    provenance={match['provenance']}")
            print(f"    confidence={match['confidence']}")
            print(f"    reason: {match['reason']}")

    # Extra low-confidence examples to confirm MANUAL_REVIEW routing.
    low_conf = [r for r in results if r["decision"] == "MANUAL_REVIEW"][:2]
    for r in low_conf:
        if r not in examples:
            examples.append(r)
            print(f"\n  [MANUAL_REVIEW extra] {r['id']} - stage_b={r['stage_b_confidence']}")
            print(f"    reason: {r['reason']}")

    print()

    # Verify every result has a non-empty reason.
    missing_reason = [r for r in results if not r.get("reason", "").strip()]
    if missing_reason:
        print(f"FAIL: {len(missing_reason)} decisions missing reason strings", file=sys.stderr)
        sys.exit(1)

    # Verify low-confidence routing.
    below_threshold = [
        r for r in results if r["stage_b_confidence"] < STAGE_B_CONFIDENCE_THRESHOLD
    ]
    not_manual = [r for r in below_threshold if r["decision"] != "MANUAL_REVIEW"]
    if not_manual:
        print(
            f"FAIL: {len(not_manual)} low-confidence items did not route to MANUAL_REVIEW",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"PASS: All {len(below_threshold)} low-confidence detections -> MANUAL_REVIEW")
    print(f"PASS: All {len(results)} decisions have readable reason strings")
    print()

    # Persist validation summary.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_by": "test_stage_c.py",
        "random_seed": RANDOM_SEED,
        "n_components": N_COMPONENTS,
        "stage_b_confidence_threshold": STAGE_B_CONFIDENCE_THRESHOLD,
        "targets": {
            "reuse_pct": TARGET_REUSE_PCT,
            "recycle_pct": TARGET_RECYCLE_PCT,
            "dispose_pct": TARGET_DISPOSE_PCT,
            "source": "stage_a/outputs/validation/validation_report.json",
        },
        "full_distribution_pct": full_dist,
        "confident_distribution_pct": confident_dist,
        "confident_n": confident_n,
        "manual_review_n": manual_n,
        "delta_vs_target_pp": {
            "reuse": pct_delta(reuse_actual, TARGET_REUSE_PCT),
            "recycle": pct_delta(recycle_actual, TARGET_RECYCLE_PCT),
            "dispose": pct_delta(dispose_actual, TARGET_DISPOSE_PCT),
        },
        "example_decisions": [
            {
                "id": e["id"],
                "material": e["material"],
                "decision": e["decision"],
                "condition_score": e["condition_score"],
                "stage_b_confidence": e["stage_b_confidence"],
                "recovery_value_score": e["recovery_value_score"],
                "provenance": e["provenance"],
                "confidence": e["confidence"],
                "reason": e["reason"],
            }
            for e in examples
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Validation summary written to: {OUTPUT_PATH}")
    print("=" * 70)


if __name__ == "__main__":
    main()
