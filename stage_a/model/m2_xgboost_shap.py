"""
Stage A - Waste Hotspot Prediction: XGBoost + SHAP Analysis
===========================================================
Project : AI-Enabled Blockchain Framework for IBS Waste
Author  : Nezha
Milestone: 2 (XGBoost baseline + SHAP explainability)

What this script does:
    1. Loads the same clean 16-feature pre-delivery dataset used in M1.
    2. Trains an XGBoost classifier with RandomizedSearchCV tuning.
    3. Evaluates XGBoost on the same hold-out test set as the RF baseline.
    4. Runs SHAP (SHapley Additive exPlanations) on the better model.
    5. Produces a comparative metrics table (RF vs XGBoost).
    6. Outputs publication-ready SHAP plots and a results JSON.

Why SHAP matters for this paper:
    Gini importance tells you which features mattered overall.
    SHAP tells you how much each feature pushed each individual prediction
    toward high-waste or low-waste, and in which direction. For a framework
    where the AI drives smart contract actions, being able to say "the model
    flagged this batch because component_type=panel AND delivery_distance
    > 400km together exceeded threshold" is far more defensible than a
    global bar chart. SHAP also handles correlated features more honestly
    than Gini importance.

Install before running (one time):
    pip install xgboost shap

Run from: stage_a/model/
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
import shap
import xgboost as xgb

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
INPUT_PATH  = Path("../data/ibs_waste_hotspot_dataset.csv")
RF_MODEL    = Path("../outputs/milestone1_improved_rf/random_forest_tuned.joblib")
M1_RESULTS_PATH = Path("../outputs/milestone1_improved_rf/milestone1_results.json")
RF_PREDS_PATH   = Path("../outputs/milestone1_improved_rf/test_predictions.csv")
import argparse
import sys
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=None, help="output folder (default ../outputs/milestone2_xgboost_shap, relative to stage_a/model)")
_ap.add_argument("--force", action="store_true", help="overwrite existing output files")
_args = _ap.parse_args()
OUTPUT_DIR  = Path(_args.out) if _args.out else Path("../outputs/milestone2_xgboost_shap")
# refuse to replace existing output files unless --force is given
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()) and not _args.force:
    sys.exit(f"ERROR: {OUTPUT_DIR.resolve()} already holds files; refusing to overwrite (use --force, or --out for a new folder)")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "high_waste_flag"
SEED   = 42

# =============================================================================
# LEAKAGE CONTROL - identical to Milestone 1. Do not change.
# Consistency with M1 is required so RF and XGBoost are evaluated
# on the same feature set.
# =============================================================================
IDENTIFIER_COLS = ["component_id", "project_id", "supplier_id", "delivery_date"]
LEAKY_COLS = [
    "waste_rate", "waste_kg",
    "contamination_level", "disposition", "waste_cause",
    "is_damaged", "is_surplus",
]
DROP_COLS = IDENTIFIER_COLS + LEAKY_COLS

# =============================================================================
# LOAD AND PREPROCESS - identical pipeline to Milestone 1
# =============================================================================
print("=" * 70)
print("Stage A - XGBoost Training + SHAP Analysis (Milestone 2)")
print("=" * 70)

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

df = pd.read_csv(INPUT_PATH)
print(f"Dataset: {len(df):,} rows, {df.shape[1]} columns")

actual_drop = [c for c in DROP_COLS if c in df.columns]
X = df.drop(columns=actual_drop + [TARGET])
y = df[TARGET]

assert TARGET not in X.columns, "Leakage: target still in X"

cat_cols = [
    c for c in X.columns
    if pd.api.types.is_object_dtype(X[c]) or pd.api.types.is_string_dtype(X[c])
]

encoders = {}
X = X.copy()
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = dict(zip(le.classes_, range(len(le.classes_))))

if X.isna().sum().sum() > 0:
    X = X.fillna(X.median(numeric_only=True))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

# =============================================================================
# LOAD RF METRICS FROM MILESTONE 1 (for the comparison table)
# =============================================================================
if M1_RESULTS_PATH.exists():
    with open(M1_RESULTS_PATH) as f:
        m1_results = json.load(f)
    rf_metrics = m1_results["metrics"]
    rf_cv      = m1_results["cross_validation"]
    print("Loaded Milestone 1 RF metrics for comparison.")
else:
    rf_metrics = {
        "train_accuracy": 0.9176, "test_accuracy": 0.7529,
        "overfit_gap": 0.1647,   "precision": 0.7987,
        "recall": 0.8038,         "f1": 0.8013,
        "roc_auc": 0.8371,        "brier_score": 0.1571,
    }
    rf_cv = {
        "accuracy": {"mean": 0.7616, "std": 0.0076},
        "roc_auc":  {"mean": 0.8342, "std": 0.0169},
        "f1":       {"mean": 0.8114, "std": 0.0091},
    }
    print("M1 results.json not found - using hardcoded M1 metrics from prior run.")

# =============================================================================
# XGBOOST HYPERPARAMETER SEARCH
# XGBoost trains trees sequentially, each correcting the previous tree's
# errors. More powerful than RF but more prone to overfitting if
# not regularized, hence reg_alpha (L1) and reg_lambda (L2) below.
# =============================================================================
print("\nRunning XGBoost hyperparameter search (RandomizedSearchCV) ...")

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb_base = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="auc",
    scale_pos_weight=pos_weight,
    random_state=SEED,
    n_jobs=-1,
)

xgb_param_grid = {
    "n_estimators":  [100, 200, 300, 400],
    "max_depth":     [4, 6, 8, 10],
    "learning_rate": [0.01, 0.05, 0.10, 0.20],
    "subsample":     [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha":     [0, 0.1, 0.5, 1.0],
    "reg_lambda":    [1.0, 2.0, 5.0],
}

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

xgb_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=xgb_param_grid,
    n_iter=25,
    scoring="roc_auc",
    cv=cv_strategy,
    random_state=SEED,
    verbose=1,
    n_jobs=-1,
)

xgb_search.fit(X_train, y_train)
xgb_model = xgb_search.best_estimator_

print("\nBest XGBoost parameters:")
for k, v in xgb_search.best_params_.items():
    print(f"  {k}: {v}")

# =============================================================================
# XGBOOST EVALUATION
# =============================================================================
print("\nEvaluating XGBoost on hold-out test set ...")

xgb_pred    = xgb_model.predict(X_test)
xgb_prob    = xgb_model.predict_proba(X_test)[:, 1]
xgb_pred_tr = xgb_model.predict(X_train)

xgb_train_acc = accuracy_score(y_train, xgb_pred_tr)
xgb_test_acc  = accuracy_score(y_test,  xgb_pred)
xgb_prec      = precision_score(y_test, xgb_pred)
xgb_rec       = recall_score(y_test, xgb_pred)
xgb_f1        = f1_score(y_test, xgb_pred)
xgb_auc       = roc_auc_score(y_test, xgb_prob)
xgb_brier     = brier_score_loss(y_test, xgb_prob)
xgb_cm        = confusion_matrix(y_test, xgb_pred)
xgb_overfit   = xgb_train_acc - xgb_test_acc

print(f"\n{'Metric':<24} {'XGBoost':>10}  {'RF (M1)':>10}")
print("-" * 48)
print(f"{'Train accuracy':<24} {xgb_train_acc:>10.4f}  {rf_metrics['train_accuracy']:>10.4f}")
print(f"{'Test accuracy':<24} {xgb_test_acc:>10.4f}  {rf_metrics['test_accuracy']:>10.4f}")
print(f"{'Overfit gap':<24} {xgb_overfit:>10.4f}  {rf_metrics['overfit_gap']:>10.4f}")
print(f"{'Precision':<24} {xgb_prec:>10.4f}  {rf_metrics['precision']:>10.4f}")
print(f"{'Recall':<24} {xgb_rec:>10.4f}  {rf_metrics['recall']:>10.4f}")
print(f"{'F1 score':<24} {xgb_f1:>10.4f}  {rf_metrics['f1']:>10.4f}")
print(f"{'ROC-AUC':<24} {xgb_auc:>10.4f}  {rf_metrics['roc_auc']:>10.4f}")
print(f"{'Brier score':<24} {xgb_brier:>10.4f}  {rf_metrics['brier_score']:>10.4f}")

print("\nClassification Report:")
print(classification_report(y_test, xgb_pred, target_names=["Normal", "HighWaste"]))

# =============================================================================
# XGBOOST CROSS-VALIDATION
# =============================================================================
print("Running 5-fold cross-validation for XGBoost ...")
xgb_cv = cross_validate(
    xgb_model, X, y,
    cv=cv_strategy,
    scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    n_jobs=-1,
)

xgb_cv_summary = {}
print(f"\n5-fold CV (mean +/- std):")
for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    s = xgb_cv[f"test_{metric}"]
    xgb_cv_summary[metric] = {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
    print(f"  {metric:<12}: {s.mean():.4f} +/- {s.std():.4f}")

winner = "XGBoost" if xgb_auc >= rf_metrics["roc_auc"] else "Random Forest"
print(f"\nModel selected for SHAP analysis: {winner} (higher ROC-AUC)")

# =============================================================================
# SELECT BEST MODEL FOR SHAP
# =============================================================================
if winner == "XGBoost":
    shap_model = xgb_model
    shap_label = "XGBoost"
else:
    if RF_MODEL.exists():
        shap_model = joblib.load(RF_MODEL)
        print(f"Loaded saved RF model from {RF_MODEL}")
    else:
        from sklearn.ensemble import RandomForestClassifier
        print("RF model file not found - retraining with M1 parameters ...")
        shap_model = RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_split=10,
            min_samples_leaf=4, max_features='sqrt',
            class_weight='balanced', random_state=SEED, n_jobs=-1,
        )
        shap_model.fit(X_train, y_train)
    shap_label = "Random Forest"

shap_X_bg = X_train

# =============================================================================
# SHAP ANALYSIS
#
# How SHAP works (plain English):
# For every prediction, SHAP computes how much each feature pushed the
# probability up or down compared to the average prediction. If the
# model's average predicted probability of high waste is 0.62, and for
# one specific batch the model predicted 0.85, SHAP tells you exactly
# which features caused that 0.23 increase.
#
# TreeExplainer is the fast, exact version for tree-based models
# (Random Forest, XGBoost).
#
# shap_values shape: (n_test_samples, n_features)
# Positive value = pushed toward high-waste (class 1)
# Negative value = pushed toward normal (class 0)
# =============================================================================
print(f"\nRunning SHAP analysis on {shap_label} ...")

explainer   = shap.TreeExplainer(shap_model, data=shap_X_bg, feature_perturbation="interventional")
shap_values = explainer.shap_values(X_test)

# For RF, shap_values returns a list [class0_values, class1_values]
if isinstance(shap_values, list):
    sv = shap_values[1]   # class 1 = high waste
else:
    sv = shap_values       # XGBoost returns a single array

print(f"SHAP values computed: {sv.shape} (test_samples x features)")

shap_importance = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": np.abs(sv).mean(axis=0),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
shap_importance["rank"] = shap_importance.index + 1
shap_importance.to_csv(OUTPUT_DIR / "shap_feature_importance.csv", index=False)

print(f"\nTop 10 features by SHAP importance:")
print(shap_importance.head(10).to_string(index=False))

# =============================================================================
# FIGURES
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Figure 1 - XGBoost confusion matrix
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(xgb_cm, cmap="Blues")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cell_labels = [["TN", "FP"], ["FN", "TP"]]
thresh = xgb_cm.max() / 2
for i in range(2):
    for j in range(2):
        color = "white" if xgb_cm[i, j] > thresh else "black"
        ax.text(j, i, f"{cell_labels[i][j]}\n{xgb_cm[i,j]}",
                ha="center", va="center", fontsize=13, color=color, fontweight="bold")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted: Normal", "Predicted: HighWaste"])
ax.set_yticklabels(["Actual: Normal", "Actual: HighWaste"])
ax.set_title("Confusion Matrix\nStage A - XGBoost", pad=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "xgb_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: xgb_confusion_matrix.png")

# Figure 2 - ROC comparison (RF vs XGBoost)
fig, ax = plt.subplots(figsize=(5.5, 4.5))

fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_prob)
ax.plot(fpr_xgb, tpr_xgb, color="steelblue", lw=2.5,
        label=f"XGBoost   AUC = {xgb_auc:.3f}")

if RF_PREDS_PATH.exists():
    rf_preds = pd.read_csv(RF_PREDS_PATH)
    prob_col = "probability_high_waste" if "probability_high_waste" in rf_preds.columns else "prob_high_waste"
    if prob_col in rf_preds.columns and "true_label" in rf_preds.columns:
        fpr_rf, tpr_rf, _ = roc_curve(rf_preds["true_label"], rf_preds[prob_col])
        ax.plot(fpr_rf, tpr_rf, color="darkorange", lw=2.5, linestyle="--",
                label=f"Random Forest   AUC = {rf_metrics['roc_auc']:.3f}")

ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle=":", label="Random baseline   AUC = 0.500")
ax.fill_between(fpr_xgb, tpr_xgb, alpha=0.06, color="steelblue")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC Curve Comparison\nStage A - RF vs XGBoost")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: roc_comparison.png")

# Figure 3 - SHAP summary (beeswarm)
fig, ax = plt.subplots(figsize=(8, 6))
shap.summary_plot(
    sv, X_test,
    feature_names=list(X_test.columns),
    max_display=15,
    show=False,
    plot_type="dot",
)
plt.title(f"SHAP Summary Plot - Stage A ({shap_label})", fontsize=11, pad=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shap_summary_beeswarm.png")

# Figure 4 - SHAP bar plot (mean absolute SHAP per feature)
fig, ax = plt.subplots(figsize=(7, 5.5))
top_n = min(15, len(shap_importance))
si_top = shap_importance.head(top_n).iloc[::-1]
bars = ax.barh(si_top["feature"], si_top["mean_abs_shap"],
               color="steelblue", edgecolor="white", height=0.6)
for bar, val in zip(bars, si_top["mean_abs_shap"]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=8)
ax.set_xlabel("Mean |SHAP value|  (average impact on model output)")
ax.set_title(f"SHAP Feature Importance\nStage A - {shap_label}")
ax.tick_params(axis="y", labelsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_bar_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: shap_bar_importance.png")

# Figure 5 - SHAP dependence plot for top feature
top_feat = shap_importance.iloc[0]["feature"]
top_feat_idx = list(X_test.columns).index(top_feat)

fig, ax = plt.subplots(figsize=(6, 4.5))
feat_vals   = X_test[top_feat].values
shap_vals_f = sv[:, top_feat_idx]
scatter = ax.scatter(feat_vals, shap_vals_f, c=feat_vals,
                     cmap="coolwarm", alpha=0.6, edgecolors="none", s=18)
plt.colorbar(scatter, ax=ax, label=f"{top_feat} encoded value")
ax.axhline(0, color="gray", lw=1, linestyle="--")
ax.set_xlabel(f"{top_feat} (encoded)")
ax.set_ylabel(f"SHAP value for {top_feat}")
ax.set_title(f"SHAP Dependence - {top_feat}\nStage A - {shap_label}")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_dependence_top_feature.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: shap_dependence_top_feature.png  (feature: {top_feat})")

# =============================================================================
# COMPARISON TABLE - CSV for the paper
# =============================================================================
comparison = pd.DataFrame({
    "Metric": [
        "Train Accuracy", "Test Accuracy", "Overfit Gap",
        "Precision", "Recall", "F1 Score", "ROC-AUC", "Brier Score",
        "CV Accuracy (mean)", "CV Accuracy (std)",
        "CV ROC-AUC (mean)", "CV ROC-AUC (std)",
    ],
    "Random Forest (M1)": [
        f"{rf_metrics['train_accuracy']*100:.2f}%",
        f"{rf_metrics['test_accuracy']*100:.2f}%",
        f"{rf_metrics['overfit_gap']*100:.2f} pp",
        f"{rf_metrics['precision']:.4f}",
        f"{rf_metrics['recall']:.4f}",
        f"{rf_metrics['f1']:.4f}",
        f"{rf_metrics['roc_auc']:.4f}",
        f"{rf_metrics['brier_score']:.4f}",
        f"{rf_cv['accuracy']['mean']*100:.2f}%",
        f"+/-{rf_cv['accuracy']['std']*100:.2f}%",
        f"{rf_cv['roc_auc']['mean']:.4f}",
        f"+/-{rf_cv['roc_auc']['std']:.4f}",
    ],
    "XGBoost (M2)": [
        f"{xgb_train_acc*100:.2f}%",
        f"{xgb_test_acc*100:.2f}%",
        f"{xgb_overfit*100:.2f} pp",
        f"{xgb_prec:.4f}",
        f"{xgb_rec:.4f}",
        f"{xgb_f1:.4f}",
        f"{xgb_auc:.4f}",
        f"{xgb_brier:.4f}",
        f"{xgb_cv_summary['accuracy']['mean']*100:.2f}%",
        f"+/-{xgb_cv_summary['accuracy']['std']*100:.2f}%",
        f"{xgb_cv_summary['roc_auc']['mean']:.4f}",
        f"+/-{xgb_cv_summary['roc_auc']['std']:.4f}",
    ],
})

comparison.to_csv(OUTPUT_DIR / "model_comparison_table.csv", index=False)
print("\nSaved: model_comparison_table.csv")
print(comparison.to_string(index=False))

# =============================================================================
# SAVE ARTIFACTS
# =============================================================================
joblib.dump(xgb_model, OUTPUT_DIR / "xgboost_tuned.joblib")
joblib.dump(encoders,  OUTPUT_DIR / "label_encoders.joblib")

xgb_preds_df = X_test.copy()
xgb_preds_df["true_label"]      = y_test.values
xgb_preds_df["predicted_label"] = xgb_pred
xgb_preds_df["prob_high_waste"]  = xgb_prob
xgb_preds_df.to_csv(OUTPUT_DIR / "xgb_test_predictions.csv", index=False)

results = {
    "milestone": "M2 XGBoost + SHAP",
    "xgboost": {
        "best_params": xgb_search.best_params_,
        "metrics": {
            "train_accuracy": round(float(xgb_train_acc), 4),
            "test_accuracy":  round(float(xgb_test_acc),  4),
            "overfit_gap":    round(float(xgb_overfit),   4),
            "precision":      round(float(xgb_prec), 4),
            "recall":         round(float(xgb_rec),  4),
            "f1":             round(float(xgb_f1),   4),
            "roc_auc":        round(float(xgb_auc),  4),
            "brier_score":    round(float(xgb_brier), 4),
        },
        "cross_validation": xgb_cv_summary,
        "confusion_matrix": {
            "TN": int(xgb_cm[0,0]), "FP": int(xgb_cm[0,1]),
            "FN": int(xgb_cm[1,0]), "TP": int(xgb_cm[1,1]),
        },
    },
    "shap": {
        "model_used": shap_label,
        "top5_features_shap": shap_importance.head(5)["feature"].tolist(),
        "top5_mean_abs_shap": shap_importance.head(5)["mean_abs_shap"].round(4).tolist(),
    },
    "winner": winner,
}
with open(OUTPUT_DIR / "milestone2_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 70)
print("MILESTONE 2 COMPLETE")
print(f"Model selected for paper: {winner}")
print(f"All outputs: {OUTPUT_DIR}/")
print("=" * 70)
print("\nMilestone 2 outputs written.")
print("Milestone 3 = results section draft for the paper.")
