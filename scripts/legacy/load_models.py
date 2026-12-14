#!/usr/bin/env python3
"""
load_models.py - Load Stage A XGBoost artifacts and Stage B calibration table.

Stage A model files live under models/ and stage_a/data/ and are loaded
read-only. Stage B does NOT run live image inference in this PoC - the
integration layer uses measured test-set AP values from the Stage B
evaluation (Table 4) as calibrated per-material detection confidence.

Located artifacts (Step 0):
    models/xgboost_tuned.joblib
    models/label_encoders.joblib
    stage_a/data/ibs_waste_hotspot_dataset.csv

If xgboost_tuned.joblib is missing, re-run stage_a/model/m2_xgboost_shap.py
(SEED=42, same feature pipeline) - do not fabricate weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

# ---------------------------------------------------------------------------
# Repository layout: scripts/ sits under the repository root
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

STAGE_A_MODEL_PATH = REPO_ROOT / "models" / "xgboost_tuned.joblib"
STAGE_A_ENCODERS_PATH = REPO_ROOT / "models" / "label_encoders.joblib"
STAGE_A_DATASET_PATH = REPO_ROOT / "stage_a" / "data" / "ibs_waste_hotspot_dataset.csv"

# ---------------------------------------------------------------------------
# Stage B measured test-set per-class AP (mAP@50) from Stage B results Table 4.
# These are REAL evaluation metrics from the project's detector benchmark,
# not invented stand-ins. Used as calibrated detection confidence in M5b.
# ---------------------------------------------------------------------------

STAGE_B_CLASS_AP: dict[str, float] = {
    "brick": 0.977,
    "concrete": 0.941,
    "tile": 0.927,
    "gypsum": 0.858,
    "wood": 0.875,
    "foam": 0.816,
    "general": 0.772,
    "stone": 0.664,
    "pipes": 0.509,
    "plastic": 0.502,
}

# Conservative default when a material label is not in the Stage B taxonomy.
# Unknown materials get a low AP so disposition errs toward human review.
UNKNOWN_MATERIAL_AP: float = 0.40

# Map Stage A dataset material labels to Stage B CODD taxonomy keys.
STAGE_A_MATERIAL_TO_STAGE_B: dict[str, str] = {
    "reinforced concrete": "concrete",
    "prestressed concrete": "concrete",
    "eps/concrete sandwich": "foam",
    "mixed (steel/copper/pvc)": "plastic",
    "composite": "general",
    "structural steel": "general",
    "aluminum/glass": "general",
}


def load_stage_a_model() -> Any:
    """Load the tuned XGBoost classifier. Raises FileNotFoundError if missing."""
    if not STAGE_A_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Stage A model not found at {STAGE_A_MODEL_PATH}. "
            "Run model/m2_xgboost_shap.py to train and save xgboost_tuned.joblib."
        )
    return joblib.load(STAGE_A_MODEL_PATH)


def load_stage_a_encoders() -> dict[str, dict[str, int]]:
    """Load categorical label encoders saved during Milestone 2 training."""
    if not STAGE_A_ENCODERS_PATH.is_file():
        raise FileNotFoundError(
            f"Stage A encoders not found at {STAGE_A_ENCODERS_PATH}. "
            "Run model/m2_xgboost_shap.py to regenerate label_encoders.joblib."
        )
    return joblib.load(STAGE_A_ENCODERS_PATH)


def normalise_stage_b_material(material: str) -> str:
    """Map arbitrary material labels to a STAGE_B_CLASS_AP key."""
    key = (material or "general").strip().lower()
    if key in STAGE_B_CLASS_AP:
        return key
    if key in STAGE_A_MATERIAL_TO_STAGE_B:
        return STAGE_A_MATERIAL_TO_STAGE_B[key]
    return key


def lookup_measured_ap(material: str) -> float:
    """
    Return the measured test-set AP (mAP@50) for a material class.

    Unknown or unmapped labels receive UNKNOWN_MATERIAL_AP (0.40) - a
    conservative default so low-confidence dispositions route to review.
    """
    normalised = normalise_stage_b_material(material)
    return STAGE_B_CLASS_AP.get(normalised, UNKNOWN_MATERIAL_AP)


def artifact_report() -> dict[str, str | None]:
    """Summary of Stage A artifacts found on disk (for logging)."""
    return {
        "stage_a_model": str(STAGE_A_MODEL_PATH) if STAGE_A_MODEL_PATH.is_file() else None,
        "stage_a_encoders": str(STAGE_A_ENCODERS_PATH) if STAGE_A_ENCODERS_PATH.is_file() else None,
        "stage_a_dataset": str(STAGE_A_DATASET_PATH) if STAGE_A_DATASET_PATH.is_file() else None,
        "stage_b_calibration": "STAGE_B_CLASS_AP (Table 4 measured test-set values)",
    }
