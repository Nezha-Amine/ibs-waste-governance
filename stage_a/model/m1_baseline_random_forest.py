"""
Stage A - Waste Hotspot Prediction: Improved Random Forest Baseline
===================================================================
Project : AI-Enabled Blockchain Framework for IBS Waste
Author  : Nezha
Version : 1.2 (tuned + leakage-corrected)

This version improves upon v1.1 by:
 - Fixing all target leakage issues
 - Adding hyperparameter tuning with RandomizedSearchCV
 - Reducing overfitting through stronger regularization
 - Adding permutation importance analysis
 - Adding calibration analysis (Brier score)
 - Producing more research-grade evaluation outputs
 - Keeping the pipeline fully reproducible

Research framing:
    Stage A is a PRE-DELIVERY hotspot predictor.
    The model predicts whether a prefab component batch is likely to
    generate excessive construction waste BEFORE the batch arrives on site.

    Therefore, only procurement-time and logistics-time features are valid.
    Any variables observed after delivery or after waste generation are
    considered leakage and are excluded.
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
INPUT_PATH = Path("../data/ibs_waste_hotspot_dataset.csv")
import argparse
import sys
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=None, help="output folder (default ../outputs/milestone1_improved_rf, relative to stage_a/model)")
_ap.add_argument("--force", action="store_true", help="overwrite existing output files")
_args = _ap.parse_args()
OUTPUT_DIR = Path(_args.out) if _args.out else Path("../outputs/milestone1_improved_rf")
# refuse to replace existing output files unless --force is given
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()) and not _args.force:
    sys.exit(f"ERROR: {OUTPUT_DIR.resolve()} already holds files; refusing to overwrite (use --force, or --out for a new folder)")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "high_waste_flag"
SEED = 42

# =============================================================================
# LEAKAGE CONTROL
# =============================================================================
IDENTIFIER_COLS = [
    "component_id",
    "project_id",
    "supplier_id",
    "delivery_date",
]

LEAKY_COLS = [
    "waste_rate",
    "waste_kg",
    "contamination_level",
    "disposition",
    "waste_cause",
    "is_damaged",
    "is_surplus",
]

DROP_COLS = IDENTIFIER_COLS + LEAKY_COLS

# =============================================================================
# LOAD DATA
# =============================================================================
print("=" * 70)
print("Stage A - Waste Hotspot Prediction")
print("Improved Random Forest Pipeline (v1.2)")
print("=" * 70)

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)

print(f"\nDataset shape: {df.shape}")
print(f"Target distribution:\n{df[TARGET].value_counts()}")
print(f"High-waste ratio: {df[TARGET].mean()*100:.2f}%")

# =============================================================================
# BUILD CLEAN FEATURE MATRIX
# =============================================================================
actual_drop = [c for c in DROP_COLS if c in df.columns]

print(f"\nRemoving leakage/identifier columns:")
for col in actual_drop:
    print(f" - {col}")

X = df.drop(columns=actual_drop + [TARGET])
y = df[TARGET]

# Safety assertion
assert TARGET not in X.columns, (
    f"Leakage detected: target column '{TARGET}' still exists in X"
)

print(f"\nClean feature matrix: {X.shape[1]} features")

# =============================================================================
# ENCODE CATEGORICAL FEATURES
# =============================================================================
cat_cols = [
    c for c in X.columns
    if pd.api.types.is_object_dtype(X[c])
    or pd.api.types.is_string_dtype(X[c])
]

num_cols = [c for c in X.columns if c not in cat_cols]

print(f"\nCategorical columns ({len(cat_cols)}):")
print(cat_cols)

print(f"\nNumeric columns ({len(num_cols)}):")
print(num_cols)

encoders = {}
X = X.copy()

for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = dict(zip(le.classes_, range(len(le.classes_))))

# Missing values
missing = X.isna().sum().sum()
if missing > 0:
    X = X.fillna(X.median(numeric_only=True))
    print(f"\nImputed {missing} missing values.")

# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y,
)

print(f"\nTrain set: {len(X_train)} rows")
print(f"Test set : {len(X_test)} rows")

# =============================================================================
# RANDOM FOREST HYPERPARAMETER SEARCH
# =============================================================================
print("\nRunning RandomizedSearchCV hyperparameter tuning...")

base_rf = RandomForestClassifier(
    random_state=SEED,
    class_weight="balanced",
    n_jobs=-1,
)

param_grid = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [8, 10, 12, 16, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED,
)

search = RandomizedSearchCV(
    estimator=base_rf,
    param_distributions=param_grid,
    n_iter=20,
    scoring="roc_auc",
    cv=cv_strategy,
    random_state=SEED,
    verbose=1,
    n_jobs=-1,
)

search.fit(X_train, y_train)

rf = search.best_estimator_

print("\nBest parameters found:")
print(search.best_params_)

# =============================================================================
# EVALUATION
# =============================================================================
print("\nEvaluating tuned model...")

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
y_train_pred = rf.predict(X_train)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
brier = brier_score_loss(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

overfit_gap = train_acc - test_acc

print("\n" + "=" * 40)
print("FINAL METRICS")
print("=" * 40)
print(f"Train Accuracy : {train_acc:.4f}")
print(f"Test Accuracy  : {test_acc:.4f}")
print(f"Overfit Gap    : {overfit_gap:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")
print(f"ROC-AUC        : {auc:.4f}")
print(f"Brier Score    : {brier:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =============================================================================
# CROSS-VALIDATION
# =============================================================================
print("\nRunning 5-fold cross-validation...")

cv_scores = cross_validate(
    rf,
    X,
    y,
    cv=cv_strategy,
    scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    n_jobs=-1,
)

cv_results = {}

for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    scores = cv_scores[f"test_{metric}"]

    cv_results[metric] = {
        "mean": round(float(scores.mean()), 4),
        "std": round(float(scores.std()), 4),
    }

    print(
        f"{metric:<12}: {scores.mean():.4f} +/- {scores.std():.4f}"
    )

# =============================================================================
# FEATURE IMPORTANCE - GINI
# =============================================================================
fi = pd.DataFrame({
    "feature": X.columns,
    "gini_importance": rf.feature_importances_,
})

fi = fi.sort_values("gini_importance", ascending=False)

print("\nTop feature importances:")
print(fi.head(10).to_string(index=False))

fi.to_csv(OUTPUT_DIR / "feature_importance_gini.csv", index=False)

# =============================================================================
# FEATURE IMPORTANCE - PERMUTATION
# =============================================================================
print("\nRunning permutation importance...")

perm = permutation_importance(
    rf,
    X_test,
    y_test,
    n_repeats=10,
    random_state=SEED,
    n_jobs=-1,
)

perm_df = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": perm.importances_mean,
    "importance_std": perm.importances_std,
})

perm_df = perm_df.sort_values(
    "importance_mean",
    ascending=False,
)

perm_df.to_csv(
    OUTPUT_DIR / "feature_importance_permutation.csv",
    index=False,
)

# =============================================================================
# PLOTS
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# -----------------------------------------------------------------------------
# CONFUSION MATRIX
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(cm, cmap="Blues")
plt.colorbar(im)

labels = [["TN", "FP"], ["FN", "TP"]]
threshold = cm.max() / 2

for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > threshold else "black"
        ax.text(
            j,
            i,
            f"{labels[i][j]}\n{cm[i, j]}",
            ha="center",
            va="center",
            fontsize=14,
            color=color,
            fontweight="bold",
        )

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted Normal", "Predicted HighWaste"])
ax.set_yticklabels(["Actual Normal", "Actual HighWaste"])
ax.set_title("Confusion Matrix - Stage A")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
plt.close()

# -----------------------------------------------------------------------------
# ROC CURVE
# -----------------------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    fpr,
    tpr,
    linewidth=2.5,
    label=f"Random Forest AUC = {auc:.3f}",
)

ax.plot([0, 1], [0, 1], linestyle="--")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - Stage A")
ax.legend(loc="lower right")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=200)
plt.close()

# -----------------------------------------------------------------------------
# GINI IMPORTANCE PLOT
# -----------------------------------------------------------------------------
fi_top = fi.head(15).iloc[::-1]

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.barh(
    fi_top["feature"],
    fi_top["gini_importance"],
)

for bar, val in zip(bars, fi_top["gini_importance"]):
    ax.text(
        val + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center",
        fontsize=8,
    )

ax.set_title("Top Feature Importances - Random Forest")
ax.set_xlabel("Gini Importance")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance_gini.png", dpi=200)
plt.close()

# -----------------------------------------------------------------------------
# CALIBRATION CURVE
# -----------------------------------------------------------------------------
prob_true, prob_pred = calibration_curve(
    y_test,
    y_prob,
    n_bins=10,
)

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(prob_pred, prob_true, marker="o", linewidth=2)
ax.plot([0, 1], [0, 1], linestyle="--")

ax.set_xlabel("Predicted Probability")
ax.set_ylabel("Observed Frequency")
ax.set_title("Calibration Curve")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "calibration_curve.png", dpi=200)
plt.close()

# =============================================================================
# SAVE ARTIFACTS
# =============================================================================
joblib.dump(rf, OUTPUT_DIR / "random_forest_tuned.joblib")
joblib.dump(encoders, OUTPUT_DIR / "label_encoders.joblib")

preds_df = X_test.copy()
preds_df["true_label"] = y_test.values
preds_df["predicted_label"] = y_pred
preds_df["probability_high_waste"] = y_prob

preds_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
)

# =============================================================================
# RESULTS JSON
# =============================================================================
results = {
    "milestone": "M1.2 Improved Random Forest",
    "version": "1.2",
    "model": "RandomForestClassifier",
    "best_params": search.best_params_,
    "dataset": {
        "rows": int(len(df)),
        "features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "removed_leaky_columns": LEAKY_COLS,
    },
    "metrics": {
        "train_accuracy": round(float(train_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "overfit_gap": round(float(overfit_gap), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "brier_score": round(float(brier), 4),
    },
    "cross_validation": cv_results,
    "confusion_matrix": {
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    },
    "top_features": fi.head(10)["feature"].tolist(),
}

with open(OUTPUT_DIR / "milestone1_results.json", "w") as f:
    json.dump(results, f, indent=2)

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)

print(f"\nFinal Test Accuracy : {test_acc:.4f}")
print(f"Final ROC-AUC       : {auc:.4f}")
print(f"Final F1 Score      : {f1:.4f}")

print(f"\nArtifacts saved to:\n{OUTPUT_DIR}")

print("\nSaved files:")
print(" - random_forest_tuned.joblib")
print(" - milestone1_results.json")
print(" - feature_importance_gini.csv")
print(" - feature_importance_permutation.csv")
print(" - confusion_matrix.png")
print(" - roc_curve.png")
print(" - calibration_curve.png")
print(" - test_predictions.csv")

print("\nResearch note:")
print(
    "The original perfect-accuracy model was invalid due to target leakage. "
    "This corrected pipeline removes post-outcome variables and evaluates "
    "generalization using cross-validation and hold-out testing."
)

print("\nDone.")
