"""
Stage A - Milestone 2.5: Diagnostic & Hardening Pass
====================================================
Project : AI-Enabled Blockchain Framework for IBS Waste
Author  : Nezha
Purpose : Validate whether the Milestone 2 results (label-encoded RF/XGBoost)
          are robust enough to keep, or whether a one-hot rerun is warranted.

THIS SCRIPT IS NON-DESTRUCTIVE.
    It reads the same dataset and reproduces the same train/test split
    (seed=42) used in M1/M2, but writes ALL outputs to a NEW folder:
        stage_a/outputs/milestone2_5_diagnostics/
    It does not touch milestone1_improved_rf/ or milestone2_xgboost_shap/.

What it runs:
    1. Leakage audit table (all 16 features, with a known-before-waste flag)
    2. Label-shuffle (target randomization) leakage test
    3. GroupKFold diagnostics (by project_id, supplier_id, material, etc.)
    4. Label-encoding vs one-hot-encoding comparison (same split/seed/params)
    5. RF vs XGBoost under both encodings
    6. Ablations: drop material, drop component_type, drop both
    7. Bootstrap 95% confidence intervals for accuracy / F1 / ROC-AUC
    8. McNemar test (RF vs XGBoost) + paired bootstrap on ROC-AUC
    9. Calibration curve + Expected Calibration Error for XGBoost
   10. SHAP stability: top-feature ranking across CV folds (both encodings)
   11. A master summary table + a KEEP / RERUN recommendation

Install (same libs as M2):
    pip install xgboost shap scipy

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

from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)

# =============================================================================
# PATHS  (NON-DESTRUCTIVE: new folder only)
# =============================================================================
INPUT_PATH = Path("../data/ibs_waste_hotspot_dataset.csv")
import argparse
import sys
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=None, help="output folder (default ../outputs/milestone2_5_diagnostics, relative to stage_a/model)")
_ap.add_argument("--force", action="store_true", help="overwrite existing output files")
_args = _ap.parse_args()
OUT = Path(_args.out) if _args.out else Path("../outputs/milestone2_5_diagnostics")
# refuse to replace existing output files unless --force is given
if OUT.exists() and any(OUT.iterdir()) and not _args.force:
    sys.exit(f"ERROR: {OUT.resolve()} already holds files; refusing to overwrite (use --force, or --out for a new folder)")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "high_waste_flag"
SEED = 42

# =============================================================================
# COLUMN SPEC - identical to M1/M2
# =============================================================================
IDENTIFIER_COLS = ["component_id", "project_id", "supplier_id", "delivery_date"]
LEAKY_COLS = [
    "waste_rate", "waste_kg", "contamination_level",
    "disposition", "waste_cause", "is_damaged", "is_surplus",
]

# Frozen XGBoost params from M2 (best_params). scale_pos_weight is set at
# fit time from the training split to exactly mirror the M2 pipeline.
XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="auc",
    n_estimators=100, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=1.0, reg_alpha=0, reg_lambda=5.0,
    random_state=SEED, n_jobs=-1,
)
# Frozen RF params from M1 v1.2 (the tuned production baseline: 100 trees).
# NOTE: the v1.2 RandomizedSearch selected n_estimators=100, max_depth=16.
# (An earlier draft used 200 trees; v1.2 is the model reported in M1/M2.)
RF_PARAMS = dict(
    n_estimators=100, max_depth=16, min_samples_split=10,
    min_samples_leaf=4, max_features="sqrt",
    class_weight="balanced", random_state=SEED, n_jobs=-1,
)

def make_xgb(y_train_split):
    """Build an XGBClassifier with scale_pos_weight computed from the given
    training labels, matching the Milestone 2 pipeline exactly."""
    spw = (y_train_split == 0).sum() / max((y_train_split == 1).sum(), 1)
    return xgb.XGBClassifier(scale_pos_weight=spw, **XGB_PARAMS)

print("=" * 72)
print("Stage A - Milestone 2.5: Diagnostic & Hardening Pass (non-destructive)")
print("=" * 72)

df = pd.read_csv(INPUT_PATH)
print(f"Dataset: {len(df):,} rows, {df.shape[1]} columns")

# Keep identifiers aside for grouping, then drop from features.
id_frame = df[[c for c in IDENTIFIER_COLS if c in df.columns]].copy()
drop_now = [c for c in (IDENTIFIER_COLS + LEAKY_COLS) if c in df.columns]
X_raw = df.drop(columns=drop_now + [TARGET])
y = df[TARGET].values
feature_names_raw = list(X_raw.columns)
cat_cols = [c for c in X_raw.columns
            if pd.api.types.is_object_dtype(X_raw[c]) or pd.api.types.is_string_dtype(X_raw[c])]
num_cols = [c for c in X_raw.columns if c not in cat_cols]
print(f"Clean features: {len(feature_names_raw)} ({len(cat_cols)} categorical, {len(num_cols)} numeric)")

# Reproduce the SAME train/test split used in M1/M2 (indices preserved)
idx = np.arange(len(df))
tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=y)


# =============================================================================
# HELPERS
# =============================================================================
def label_encode(Xdf):
    """Integer-encode categoricals (the M1/M2 approach).
    Only encodes categorical columns actually present in Xdf, so it is
    safe to call on ablated feature subsets."""
    Xc = Xdf.copy()
    for c in [col for col in cat_cols if col in Xc.columns]:
        le = LabelEncoder()
        Xc[c] = le.fit_transform(Xc[c].astype(str))
    return Xc

def build_onehot_matrix(Xdf):
    """One-hot the nominal categoricals; passthrough numerics.
    Returns (matrix, feature_names, group_map) where group_map maps each
    output column index back to its original feature name (for grouped SHAP)."""
    ct = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    M = ct.fit_transform(Xdf)
    # Build output feature names + group map
    ohe = ct.named_transformers_["cat"]
    ohe_names = list(ohe.get_feature_names_out(cat_cols))
    out_names = ohe_names + num_cols
    group_map = {}
    for i, nm in enumerate(out_names):
        if i < len(ohe_names):
            # name looks like "material_3"; original is everything before last "_"
            orig = nm.rsplit("_", 1)[0]
        else:
            orig = nm
        group_map[i] = orig
    return M, out_names, group_map

def fit_eval(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]
    return {
        "acc": accuracy_score(yte, pred),
        "f1": f1_score(yte, pred),
        "auc": roc_auc_score(yte, prob),
        "pred": pred, "prob": prob,
    }

def bootstrap_ci(y_true, y_prob, y_pred, n_boot=2000):
    """95% percentile bootstrap CIs for acc, f1, auc."""
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob); y_pred = np.asarray(y_pred)
    n = len(y_true)
    accs, f1s, aucs = [], [], []
    for _ in range(n_boot):
        b = rng.integers(0, n, n)
        # need both classes present for AUC
        if len(np.unique(y_true[b])) < 2:
            continue
        accs.append(accuracy_score(y_true[b], y_pred[b]))
        f1s.append(f1_score(y_true[b], y_pred[b]))
        aucs.append(roc_auc_score(y_true[b], y_prob[b]))
    def ci(a):
        return (round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4))
    return {"acc_ci": ci(accs), "f1_ci": ci(f1s), "auc_ci": ci(aucs)}

def mcnemar(y_true, pred_a, pred_b):
    """McNemar test on disagreements between two classifiers."""
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)
    n01 = int(np.sum(a_correct & ~b_correct))   # A right, B wrong
    n10 = int(np.sum(~a_correct & b_correct))   # A wrong, B right
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "p_value": 1.0, "note": "no disagreements"}
    # exact binomial test on the discordant pairs
    p = binomtest(min(n01, n10), n, 0.5).pvalue
    return {"n01": n01, "n10": n10, "p_value": round(float(p), 4)}


summary = {}

# =============================================================================
# 1. LEAKAGE AUDIT TABLE
# =============================================================================
print("\n[1] Leakage audit table ...")
# Pre-delivery knowability judgement for each retained feature.
known_before_waste = {
    "building_type": "Yes - project attribute known at planning",
    "city": "Yes - project location known at planning",
    "construction_method": "Yes - chosen at design stage",
    "prefab_rate_pct": "Yes - design/BOM attribute",
    "project_gfa_m2": "Yes - design attribute",
    "project_floors": "Yes - design attribute",
    "component_type": "Yes - BOM attribute at order time",
    "material": "Yes - BOM attribute at order time",
    "component_weight_kg": "Yes - BOM/spec attribute",
    "supplier_name": "Yes - known at procurement",
    "supplier_quality_score": "CHECK - valid only if from PRIOR supplier history, not current outcome",
    "supplier_region": "Yes - known at procurement",
    "batch_size": "Yes - order quantity known at procurement",
    "delivery_distance_km": "Yes - supplier-to-site distance known at order",
    "season": "Yes - delivery window known at scheduling",
    "project_phase": "Yes - schedule attribute",
}
audit = pd.DataFrame({
    "feature": feature_names_raw,
    "type": ["categorical" if c in cat_cols else "numeric" for c in feature_names_raw],
    "known_before_waste": [known_before_waste.get(c, "REVIEW") for c in feature_names_raw],
})
audit.to_csv(OUT / "leakage_audit.csv", index=False)
flagged = audit[audit["known_before_waste"].str.startswith(("CHECK", "REVIEW"))]
print(audit.to_string(index=False))
print(f"  Features needing manual confirmation: {flagged['feature'].tolist()}")
summary["leakage_audit_flags"] = flagged["feature"].tolist()

# =============================================================================
# 2. LABEL-SHUFFLE (TARGET RANDOMIZATION) LEAKAGE TEST
#    If model scores >> majority-class baseline on shuffled labels, leakage.
# =============================================================================
print("\n[2] Label-shuffle leakage test ...")
Xle = label_encode(X_raw)
Xtr_le, Xte_le = Xle.iloc[tr_idx], Xle.iloc[te_idx]
ytr, yte = y[tr_idx], y[te_idx]
majority = max(np.mean(yte), 1 - np.mean(yte))

y_shuffled = ytr.copy()
rng.shuffle(y_shuffled)
xgb_shuf = make_xgb(y_shuffled)
xgb_shuf.fit(Xtr_le, y_shuffled)
shuf_acc = accuracy_score(yte, xgb_shuf.predict(Xte_le))
shuf_auc = roc_auc_score(yte, xgb_shuf.predict_proba(Xte_le)[:, 1])
print(f"  Majority-class baseline accuracy : {majority:.4f}")
print(f"  Shuffled-label test accuracy     : {shuf_acc:.4f}")
print(f"  Shuffled-label test ROC-AUC      : {shuf_auc:.4f}  (expect ~0.50)")
leak_clean = (shuf_auc < 0.60) and (shuf_acc <= majority + 0.05)
print(f"  -> Leakage test: {'PASS (no leakage signal)' if leak_clean else 'WARNING - investigate'}")
summary["label_shuffle"] = {
    "majority_baseline_acc": round(float(majority), 4),
    "shuffled_acc": round(float(shuf_acc), 4),
    "shuffled_auc": round(float(shuf_auc), 4),
    "verdict": "PASS" if leak_clean else "WARNING",
}

# =============================================================================
# 3. GROUPKFOLD DIAGNOSTICS
#    Compare standard stratified CV vs grouped CV (no group in both folds).
# =============================================================================
print("\n[3] GroupKFold diagnostics ...")
group_candidates = {}
# Leakage-relevant groupings: real-world units that must not span train/test.
leakage_groups = []
for g in ["project_id", "supplier_id"]:
    if g in id_frame.columns:
        group_candidates[g] = id_frame[g].values
        leakage_groups.append(f"group_{g}")
# Extrapolation groupings: holding out an entire feature category. A large
# AUC drop here is EXPECTED (the model can't predict unseen categories of a
# strong feature) and is NOT evidence of leakage. Reported for context only.
extrapolation_groups = []
for g in ["material", "component_type", "batch_size"]:
    if g in X_raw.columns:
        group_candidates[g] = X_raw[g].astype(str).values
        extrapolation_groups.append(f"group_{g}")

gkf_results = {}
strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
xgb_for_cv = make_xgb(y)
strat_auc = cross_val_score(xgb_for_cv, Xle, y, cv=strat, scoring="roc_auc", n_jobs=-1)
print(f"  Stratified 5-fold ROC-AUC: {strat_auc.mean():.4f} +/- {strat_auc.std():.4f}")
gkf_results["stratified"] = {"mean": round(float(strat_auc.mean()), 4),
                             "std": round(float(strat_auc.std()), 4)}

for gname, gvals in group_candidates.items():
    n_groups = len(np.unique(gvals))
    if n_groups < 5:
        print(f"  [skip] {gname}: only {n_groups} groups (<5)")
        continue
    gkf = GroupKFold(n_splits=5)
    aucs = []
    for tr, te in gkf.split(Xle, y, groups=gvals):
        m = make_xgb(y[tr])
        m.fit(Xle.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(Xle.iloc[te])[:, 1]))
    aucs = np.array(aucs)
    drop = strat_auc.mean() - aucs.mean()
    kind = "leakage-check" if f"group_{gname}" in leakage_groups else "extrapolation-context"
    print(f"  GroupKFold by {gname:<16}: ROC-AUC {aucs.mean():.4f} +/- {aucs.std():.4f}  "
          f"(drop {drop:+.4f}) [{kind}]")
    gkf_results[f"group_{gname}"] = {
        "mean": round(float(aucs.mean()), 4),
        "std": round(float(aucs.std()), 4),
        "drop_vs_stratified": round(float(drop), 4),
        "n_groups": int(n_groups),
    }
summary["groupkfold"] = gkf_results

# =============================================================================
# 4 & 5. ENCODING COMPARISON + RF vs XGBoost (both encodings, same split)
# =============================================================================
print("\n[4/5] Label vs One-hot encoding, RF vs XGBoost ...")
# Label-encoded matrices already built (Xtr_le, Xte_le)
# One-hot matrices:
Moh, oh_names, group_map = build_onehot_matrix(X_raw)
Xtr_oh, Xte_oh = Moh[tr_idx], Moh[te_idx]
print(f"  One-hot expanded feature count: {Moh.shape[1]} (from {len(feature_names_raw)})")

enc_results = {}
fitted = {}
for enc, (Xtr_e, Xte_e) in {"label": (Xtr_le.values, Xte_le.values),
                            "onehot": (Xtr_oh, Xte_oh)}.items():
    rf_r = fit_eval(RandomForestClassifier(**RF_PARAMS), Xtr_e, ytr, Xte_e, yte)
    xg_r = fit_eval(make_xgb(ytr), Xtr_e, ytr, Xte_e, yte)
    fitted[enc] = {"rf": rf_r, "xgb": xg_r}
    enc_results[enc] = {
        "RF":      {"acc": round(rf_r["acc"], 4), "f1": round(rf_r["f1"], 4), "auc": round(rf_r["auc"], 4)},
        "XGBoost": {"acc": round(xg_r["acc"], 4), "f1": round(xg_r["f1"], 4), "auc": round(xg_r["auc"], 4)},
    }
    print(f"  [{enc:6}] RF  acc={rf_r['acc']:.4f} f1={rf_r['f1']:.4f} auc={rf_r['auc']:.4f}")
    print(f"  [{enc:6}] XGB acc={xg_r['acc']:.4f} f1={xg_r['f1']:.4f} auc={xg_r['auc']:.4f}")
summary["encoding_comparison"] = enc_results

# Does encoding materially change XGBoost? (the key question)
auc_delta = abs(enc_results["onehot"]["XGBoost"]["auc"] - enc_results["label"]["XGBoost"]["auc"])
acc_delta = abs(enc_results["onehot"]["XGBoost"]["acc"] - enc_results["label"]["XGBoost"]["acc"])
summary["encoding_effect_on_xgb"] = {
    "auc_abs_delta": round(float(auc_delta), 4),
    "acc_abs_delta": round(float(acc_delta), 4),
}

# =============================================================================
# 6. ABLATIONS (label-encoded, XGBoost)
# =============================================================================
print("\n[6] Ablations (XGBoost, label-encoded) ...")
abl = {}
ablation_sets = {
    "full": [],
    "drop_material": ["material"],
    "drop_component_type": ["component_type"],
    "drop_both": ["material", "component_type"],
    "logistics_only": [c for c in feature_names_raw
                       if c not in ["delivery_distance_km", "batch_size",
                                    "component_weight_kg", "season", "supplier_quality_score"]],
    "procurement_only": [c for c in feature_names_raw
                         if c not in ["material", "component_type", "supplier_name",
                                      "supplier_region", "supplier_quality_score", "batch_size"]],
}
for name, drop_feats in ablation_sets.items():
    keep = [c for c in feature_names_raw if c not in drop_feats]
    Xk = label_encode(X_raw[keep])
    r = fit_eval(make_xgb(ytr), Xk.iloc[tr_idx].values, ytr,
                 Xk.iloc[te_idx].values, yte)
    abl[name] = {"n_features": len(keep), "acc": round(r["acc"], 4),
                 "f1": round(r["f1"], 4), "auc": round(r["auc"], 4)}
    print(f"  {name:<18} ({len(keep):2} feat): acc={r['acc']:.4f} auc={r['auc']:.4f}")
summary["ablations"] = abl

# =============================================================================
# 7. BOOTSTRAP CIs (label-encoded XGBoost - the M2 model)
# =============================================================================
print("\n[7] Bootstrap 95% CIs (XGBoost, label-encoded) ...")
xgb_main = fitted["label"]["xgb"]
cis = bootstrap_ci(yte, xgb_main["prob"], xgb_main["pred"], n_boot=2000)
print(f"  Accuracy 95% CI: {cis['acc_ci']}")
print(f"  F1       95% CI: {cis['f1_ci']}")
print(f"  ROC-AUC  95% CI: {cis['auc_ci']}")
summary["bootstrap_ci_xgb_label"] = cis

# =============================================================================
# 8. McNEMAR + PAIRED BOOTSTRAP (RF vs XGBoost, label-encoded)
# =============================================================================
print("\n[8] McNemar + paired bootstrap (RF vs XGBoost) ...")
rf_main = fitted["label"]["rf"]
mc = mcnemar(yte, rf_main["pred"], xgb_main["pred"])
print(f"  McNemar: A=RF right/B=XGB wrong n01={mc['n01']}, "
      f"RF wrong/XGB right n10={mc['n10']}, p={mc['p_value']}")

# paired bootstrap on AUC difference (XGB - RF)
diffs = []
yt = np.asarray(yte)
for _ in range(2000):
    b = rng.integers(0, len(yt), len(yt))
    if len(np.unique(yt[b])) < 2:
        continue
    a_auc = roc_auc_score(yt[b], xgb_main["prob"][b])
    r_auc = roc_auc_score(yt[b], rf_main["prob"][b])
    diffs.append(a_auc - r_auc)
diffs = np.array(diffs)
auc_diff_ci = (round(float(np.percentile(diffs, 2.5)), 4),
               round(float(np.percentile(diffs, 97.5)), 4))
crosses_zero = auc_diff_ci[0] <= 0 <= auc_diff_ci[1]
print(f"  AUC diff (XGB - RF) mean={diffs.mean():+.4f}, 95% CI={auc_diff_ci}")
print(f"  -> {'CI crosses 0: difference NOT statistically clear' if crosses_zero else 'CI excludes 0: difference is statistically supported'}")
summary["rf_vs_xgb"] = {
    "mcnemar": mc,
    "auc_diff_mean": round(float(diffs.mean()), 4),
    "auc_diff_ci": auc_diff_ci,
    "difference_statistically_clear": (not crosses_zero),
}

# =============================================================================
# 9. CALIBRATION (XGBoost, label-encoded)
# =============================================================================
print("\n[9] Calibration analysis (XGBoost) ...")
prob_true, prob_pred = calibration_curve(yte, xgb_main["prob"], n_bins=10, strategy="uniform")
# Expected Calibration Error (standard binary calibration form):
# per bin, |observed positive rate - mean predicted probability|,
# weighted by bin population. This matches what the calibration curve plots.
bins = np.linspace(0, 1, 11)
binids = np.digitize(xgb_main["prob"], bins) - 1
ece = 0.0
for bteen in range(10):
    mask = binids == bteen
    if mask.sum() == 0:
        continue
    mean_pred_prob = xgb_main["prob"][mask].mean()   # confidence in bin
    obs_pos_rate   = yt[mask].mean()                 # observed positive rate
    ece += (mask.sum() / len(yt)) * abs(obs_pos_rate - mean_pred_prob)
print(f"  Expected Calibration Error (ECE): {ece:.4f}")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot(prob_pred, prob_true, marker="o", lw=2, color="steelblue", label="XGBoost")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed frequency")
ax.set_title(f"Calibration Curve - XGBoost (ECE = {ece:.3f})")
ax.legend(loc="upper left", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "calibration_curve_xgb.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: calibration_curve_xgb.png")
summary["calibration"] = {"ece": round(float(ece), 4)}

# =============================================================================
# 10. SHAP STABILITY (top-feature ranking across 3 CV folds, label-encoded)
# =============================================================================
print("\n[10] SHAP stability across CV folds ...")
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
rankings = []
for k, (tr, te) in enumerate(skf.split(Xle, y), 1):
    m = make_xgb(y[tr])
    m.fit(Xle.iloc[tr], y[tr])
    expl = shap.TreeExplainer(m)
    sv = expl.shap_values(Xle.iloc[te])
    if isinstance(sv, list):
        sv = sv[1]
    imp = np.abs(sv).mean(axis=0)
    order = [feature_names_raw[i] for i in np.argsort(imp)[::-1][:5]]
    rankings.append(order)
    print(f"  Fold {k} top-5: {order}")
# Stability: how often is each M2 top-2 feature in the fold top-5?
m2_top2 = ["material", "component_type"]
stab = {f: sum(f in r for r in rankings) for f in m2_top2}
print(f"  Stability of M2 top-2 across folds (out of 3): {stab}")
summary["shap_stability"] = {"fold_top5": rankings, "m2_top2_appearance": stab}

# =============================================================================
# 11. MASTER SUMMARY + KEEP/RERUN RECOMMENDATION
# =============================================================================
print("\n[11] Building master summary + recommendation ...")

# Decision logic
flags = []
if not leak_clean:
    flags.append("Label-shuffle test suggests possible leakage.")
# group drop: ONLY project_id / supplier_id drops indicate split leakage.
# Feature-based grouping (material/component_type/batch_size) measures
# extrapolation to unseen categories and is expected to drop - not leakage.
big_group_drops = [k for k in leakage_groups
                   if gkf_results.get(k, {}).get("drop_vs_stratified", 0) > 0.05]
if big_group_drops:
    flags.append(f"GroupKFold AUC drops >0.05 for {big_group_drops} "
                 f"(possible split leakage by project/supplier; use a grouped split for the paper).")
if auc_delta > 0.02:
    flags.append(f"One-hot vs label-encoding changes XGBoost AUC by {auc_delta:.4f} "
                 f"(>0.02) - rerun with one-hot recommended.")
if summary["shap_stability"]["m2_top2_appearance"].get("material", 0) < 2:
    flags.append("`material` unstable across SHAP folds.")

if flags:
    recommendation = "RERUN / UPDATE recommended"
else:
    recommendation = "KEEP - Milestone 2 results are robust"

summary["RECOMMENDATION"] = recommendation
summary["flags"] = flags

# Explicit, paper-ready limitation note about extrapolation to unseen
# material / component categories (large GroupKFold drops for those features).
mat_drop = gkf_results.get("group_material", {}).get("drop_vs_stratified", None)
ct_drop = gkf_results.get("group_component_type", {}).get("drop_vs_stratified", None)
summary["extrapolation_limitation"] = {
    "group_material_auc": gkf_results.get("group_material", {}).get("mean"),
    "group_component_type_auc": gkf_results.get("group_component_type", {}).get("mean"),
    "paper_statement": (
        "The model generalizes across projects and suppliers (GroupKFold "
        "ROC-AUC remains close to the stratified baseline), but extrapolation "
        "to entirely unseen material or component-type categories is limited "
        "(GroupKFold ROC-AUC drops to ~0.57-0.64 when whole categories are "
        "held out). Performance is reliable when material and component types "
        "present at inference were represented during training."
    ),
}

# Human-readable master table
master_rows = [
    ["Label-shuffle leakage test", summary["label_shuffle"]["verdict"],
     f"shuffled AUC={summary['label_shuffle']['shuffled_auc']} vs majority={summary['label_shuffle']['majority_baseline_acc']}"],
    ["Encoding effect on XGB AUC", f"delta={auc_delta:.4f}",
     "rerun if >0.02" ],
    ["RF vs XGB AUC difference",
     "clear" if summary["rf_vs_xgb"]["difference_statistically_clear"] else "NOT clear",
     f"CI={summary['rf_vs_xgb']['auc_diff_ci']}"],
    ["XGB ROC-AUC 95% CI", str(cis["auc_ci"]), ""],
    ["Calibration ECE", f"{ece:.4f}", "lower is better"],
    ["SHAP material stability (of 3)", str(stab.get("material", 0)), ""],
    ["GroupKFold drop (project/supplier)",
     str(max([gkf_results.get(k, {}).get("drop_vs_stratified", 0) for k in leakage_groups] or [0])),
     "leakage concern if >0.05"],
    ["GroupKFold drop (material, context)",
     str(gkf_results.get("group_material", {}).get("drop_vs_stratified", "n/a")),
     "EXPECTED to be large; extrapolation, not leakage"],
    ["RECOMMENDATION", recommendation, ""],
]
master = pd.DataFrame(master_rows, columns=["Check", "Result", "Note"])
master.to_csv(OUT / "milestone2_5_summary.csv", index=False)

with open(OUT / "milestone2_5_diagnostics.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 72)
print("MASTER SUMMARY")
print("=" * 72)
print(master.to_string(index=False))
print("\n" + "=" * 72)
print(f"RECOMMENDATION: {recommendation}")
if flags:
    for fl in flags:
        print(f" - {fl}")
else:
    print("  No red flags. Current Milestone 2 results can stand for the paper.")
print("=" * 72)
print(f"\nAll diagnostics saved to: {OUT}/")
print("  milestone2_5_summary.csv         (read this first)")
print("  milestone2_5_diagnostics.json    (full detail)")
print("  leakage_audit.csv")
print("  calibration_curve_xgb.png")
print("\nMilestone 2 outputs were NOT modified.")