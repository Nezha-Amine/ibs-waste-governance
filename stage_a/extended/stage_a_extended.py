"""
Stage A extended evaluation (Nov 2026 revision).

Adds, on top of the original milestone 2 / 2.5 results:
  1. Exact reproduction of the authoritative test metrics from the saved model predictions.
  2. Bayes-optimal ceiling: because the generator is known, P(high_waste | features) can be
     computed in closed form. This gives the best accuracy / AUC any model could reach.
  3. DeLong 95% CIs for ROC-AUC and DeLong paired tests (XGB vs RF, XGB vs Bayes).
  4. Extra baselines on the same split: majority class, component-type prior, logistic regression.
  5. Precision-recall curve and average precision.
  6. Out-of-sample evaluation on 20,000 fresh generator draws from unseen projects.
  7. Learning curve (training size 250 to 20,000) to estimate how many labelled records a
     real deployment would need to approach the ceiling.
  8. Distribution-shift scenarios (supplier mix, season, prefab rate).
Outputs: stage_a_extended_results.json and figures (in this folder, or --out DIR; refuses to
overwrite them unless --force is given).
"""
import json, warnings
warnings.filterwarnings("ignore")
from common import *
import joblib, xgboost as xgb
from scipy import stats
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score,
                             recall_score, average_precision_score, precision_recall_curve,
                             roc_curve, brier_score_loss)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path as _Path
_STAGE_A = _Path(__file__).resolve().parent.parent
M = str(_STAGE_A / "outputs")
import argparse, sys
_ap = argparse.ArgumentParser()
_ap.add_argument("--out", default=None, help="output folder (default stage_a/extended)")
_ap.add_argument("--force", action="store_true", help="overwrite existing output files")
_args = _ap.parse_args()
_OUT_DIR = _Path(_args.out).resolve() if _args.out else _STAGE_A / "extended"
# refuse to replace shipped results unless --force is given
for _name in ("stage_a_extended_results.json", "Fig_stageA_pr.png", "Fig_stageA_learning_curve.png"):
    if (_OUT_DIR / _name).exists() and not _args.force:
        sys.exit(f"ERROR: {_OUT_DIR / _name} already exists; refusing to overwrite (use --force, or --out for a new folder)")
_OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = {}
rng = np.random.default_rng(42)

# ---------------- DeLong ----------------
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2

def _delong_cov(y, preds):
    y = np.asarray(y); pos = preds[:, y == 1]; neg = preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]; k = preds.shape[0]
    tx = np.array([_midrank(p) for p in pos]); ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(np.r_[pos[r], neg[r]]) for r in range(k)])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return auc, S

def delong_ci(y, p):
    auc, S = _delong_cov(y, np.atleast_2d(p)); se = np.sqrt(S[0, 0])
    return float(auc[0]), [float(auc[0] - 1.96 * se), float(auc[0] + 1.96 * se)]

def delong_test(y, p1, p2):
    auc, S = _delong_cov(y, np.vstack([p1, p2]))
    d = auc[0] - auc[1]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    z = d / se; return float(d), float(2 * stats.norm.sf(abs(z)))

def metrics(y, p, thr=0.5):
    pr = (p >= thr).astype(int)
    return dict(acc=accuracy_score(y, pr), auc=roc_auc_score(y, p), f1=f1_score(y, pr),
                precision=precision_score(y, pr), recall=recall_score(y, pr),
                ap=average_precision_score(y, p), brier=brier_score_loss(y, p))

def r4(d): return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}

# ---------------- 1. reproduce from saved predictions ----------------
df = pd.read_csv(DATA)
xg = pd.read_csv(f"{M}/milestone2_xgboost_shap/xgb_test_predictions.csv")
rf = pd.read_csv(f"{M}/milestone1_improved_rf/test_predictions.csv")
assert (xg.true_label.values == rf.true_label.values).all()
yte = xg.true_label.values
p_xgb = xg.prob_high_waste.values; p_rf = rf.probability_high_waste.values

# decode encoded test rows back to raw categories (LabelEncoder = sorted classes)
dec = {c: sorted(df[c].astype(str).unique()) for c in ["component_type", "season"]}
raw_te = xg.copy()
raw_te["component_type"] = [dec["component_type"][i] for i in xg.component_type]
raw_te["season"] = [dec["season"][i] for i in xg.season]
p_bayes = bayes_p(raw_te)

OUT["reproduced_test"] = {"xgboost": r4(metrics(yte, p_xgb)), "random_forest": r4(metrics(yte, p_rf))}

# ---------------- 2/3. Bayes ceiling + DeLong ----------------
OUT["bayes_ceiling_test"] = r4(metrics(yte, p_bayes))
OUT["bayes_ceiling_test"]["note"] = ("Bayes-optimal classifier using the true generator probability "
                                     "P(waste_rate>0.02 | features); upper bound for any model on this test set.")
de = {}
for name, p in [("xgboost", p_xgb), ("random_forest", p_rf), ("bayes", p_bayes)]:
    a, ci = delong_ci(yte, p); de[name] = {"auc": round(a, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
d, pv = delong_test(yte, p_xgb, p_rf); de["xgb_vs_rf"] = {"auc_diff": round(d, 4), "p": round(pv, 4)}
d, pv = delong_test(yte, p_bayes, p_xgb); de["bayes_vs_xgb"] = {"auc_diff": round(d, 4), "p": round(pv, 4)}
OUT["delong"] = de

# ---------------- 4. baselines on the same split ----------------
X = encode(df, df); y = df[TARGET].values
Xtr, Xte, ytr, yte2 = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
assert (yte2 == yte).all()
raw_tr = df.loc[Xtr.index]; raw_te2 = df.loc[Xte.index]
base = {}
base["majority"] = {"acc": round(float((yte == 1).mean()), 4), "auc": 0.5}
prior = raw_tr.groupby("component_type")[TARGET].mean()
p_prior = raw_te2.component_type.map(prior).fillna(ytr.mean()).values
base["component_type_prior"] = r4(metrics(yte, p_prior))
cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(df[c])]; num = [c for c in X.columns if c not in cat]
lr = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                      ("n", StandardScaler(), num)]),
                   LogisticRegression(max_iter=2000, C=1.0))
lr.fit(raw_tr[X.columns], ytr); p_lr = lr.predict_proba(raw_te2[X.columns])[:, 1]
base["logistic_regression"] = r4(metrics(yte, p_lr))
a, ci = delong_ci(yte, p_lr); base["logistic_regression"]["auc_ci95"] = [round(ci[0], 4), round(ci[1], 4)]
d, pv = delong_test(yte, p_xgb, p_lr); base["xgb_vs_lr"] = {"auc_diff": round(d, 4), "p": round(pv, 4)}
d, pv = delong_test(yte, p_xgb, p_prior); base["xgb_vs_prior"] = {"auc_diff": round(d, 4), "p": round(pv, 4)}
OUT["baselines_test"] = base

# ---------------- 6. fresh population evaluation of the saved model ----------------
model = joblib.load(f"{M}/milestone2_xgboost_shap/xgboost_tuned.joblib")
pop = gen(20000, seed=20261117)
Xp = encode(pop, df); yp = pop[TARGET].values
pp = model.predict_proba(Xp)[:, 1]; pb = bayes_p(pop)
def bs_ci(y, p, f, B=1000):
    idx = np.arange(len(y)); v = []
    for _ in range(B):
        s = rng.choice(idx, len(idx)); v.append(f(y[s], p[s]))
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
acc_f = lambda a, b: accuracy_score(a, (b >= .5).astype(int))
OUT["fresh_population_20000"] = {
    "xgboost_saved_model": {**r4(metrics(yp, pp)), "acc_ci95": bs_ci(yp, pp, acc_f, 300)},
    "bayes": {**r4(metrics(yp, pb)), "acc_ci95": bs_ci(yp, pb, acc_f, 300)},
    "positive_rate": round(float(yp.mean()), 4),
    "note": "20,000 records from new projects (seed 20261117), never seen in training.",
}
OUT["fresh_population_20000"]["fraction_of_bayes_accuracy"] = round(
    OUT["fresh_population_20000"]["xgboost_saved_model"]["acc"] / OUT["fresh_population_20000"]["bayes"]["acc"], 4)

# ---------------- 7. learning curve ----------------
params = {k: v for k, v in model.get_params().items() if v is not None and k not in ("missing", "n_jobs", "scale_pos_weight")}
sizes = [250, 500, 1020, 2000, 5000, 10000, 20000]
big = gen(20000 * 5 + 1000, seed=777)
lc = {"sizes": sizes, "xgb_acc": [], "xgb_acc_sd": [], "xgb_auc": [], "lr_acc": [], "lr_acc_sd": []}
for n in sizes:
    a1, a2, au = [], [], []
    for rep in range(5):
        tr = big.sample(n, random_state=rep * 13 + n)
        Xt = encode(tr, df); yt = tr[TARGET].values
        pw = (yt == 0).sum() / max((yt == 1).sum(), 1)
        mm = xgb.XGBClassifier(**params, scale_pos_weight=pw, n_jobs=4).fit(Xt, yt)
        q = mm.predict_proba(Xp)[:, 1]; a1.append(acc_f(yp, q)); au.append(roc_auc_score(yp, q))
        l2 = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                              ("n", StandardScaler(), num)]),
                           LogisticRegression(max_iter=2000)).fit(tr[X.columns], yt)
        a2.append(acc_f(yp, l2.predict_proba(pop[X.columns])[:, 1]))
    lc["xgb_acc"].append(round(float(np.mean(a1)), 4)); lc["xgb_acc_sd"].append(round(float(np.std(a1)), 4))
    lc["xgb_auc"].append(round(float(np.mean(au)), 4))
    lc["lr_acc"].append(round(float(np.mean(a2)), 4)); lc["lr_acc_sd"].append(round(float(np.std(a2)), 4))
    print("lc", n, lc["xgb_acc"][-1], lc["lr_acc"][-1])
lc["bayes_acc"] = OUT["fresh_population_20000"]["bayes"]["acc"]
lc["note"] = "XGBoost uses the saved model's hyperparameters; 5 resamples per size; evaluated on the same 20,000 fresh records."
OUT["learning_curve"] = lc

# ---------------- 8. distribution shift ----------------
shift = {}
def scen(name, filt):
    sub = pop[filt(pop)]; q = model.predict_proba(encode(sub, df))[:, 1]
    shift[name] = {"n": int(len(sub)), "pos_rate": round(float(sub[TARGET].mean()), 4),
                   "xgb_acc": round(acc_f(sub[TARGET].values, q), 4),
                   "bayes_acc": round(acc_f(sub[TARGET].values, bayes_p(sub)), 4),
                   "xgb_auc": round(roc_auc_score(sub[TARGET].values, q), 4)}
scen("imported_suppliers_only", lambda d: d.supplier_region == "Imported")
scen("domestic_suppliers_only", lambda d: d.supplier_region == "Domestic")
scen("winter_only", lambda d: d.season == "Winter")
scen("high_prefab_rate_ge_80", lambda d: d.prefab_rate_pct >= 80)
scen("low_prefab_rate_lt_55", lambda d: d.prefab_rate_pct < 55)
OUT["distribution_shift"] = shift

# ---------------- generator plausibility (corrected units) ----------------
proj = df.groupby("project_id").agg(w=("waste_kg", "sum"), g=("project_gfa_m2", "first"))
OUT["generator_units_check"] = {
    "component_waste_fraction_mean": round(float(df.waste_rate.mean()), 4),
    "component_waste_fraction_median": round(float(df.waste_rate.median()), 4),
    "component_waste_fraction_p5_p95": [round(float(df.waste_rate.quantile(.05)), 4), round(float(df.waste_rate.quantile(.95)), 4)],
    "high_waste_threshold": 0.02,
    "positive_rate": round(float(df[TARGET].mean()), 4),
    "note": ("waste_rate is a dimensionless component-level fraction (kg wasted per kg of component). "
             "It is NOT comparable to site WGR in t/m2 of GFA. The earlier '0.025 t/m2 within range' "
             "statement mixed these units and must be removed."),
    "synthetic_disposition_split_pct": {k: round(float(v) * 100, 1) for k, v in df.disposition.value_counts(normalize=True).items()},
    "lachimpadi_ibs_split_pct": {"Reuse": 87.9, "Recycle": 6.2, "Dispose": 5.9},
}

json.dump(OUT, open(_OUT_DIR / "stage_a_extended_results.json", "w"), indent=2)

# ---------------- figures ----------------
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": .6})
# PR curve
fig, ax = plt.subplots(figsize=(5.2, 4.2))
for p, lab, c, ls in [(p_xgb, "XGBoost", C[0], "-"), (p_rf, "Random Forest", C[1], "--"),
                      (p_lr, "Logistic regression", C[2], "-."), (p_bayes, "Bayes-optimal (generator)", "#52514e", ":")]:
    pr, rc, _ = precision_recall_curve(yte, p)
    ax.plot(rc, pr, color=c, ls=ls, lw=2, label=f"{lab} (AP {average_precision_score(yte, p):.3f})")
ax.axhline(yte.mean(), color="#9a9994", lw=1, ls=(0, (2, 2)))
ax.text(0.02, yte.mean() + .01, f"prevalence {yte.mean():.3f}", fontsize=8, color="#52514e")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0.5, 1.01); ax.legend(fontsize=8, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(_OUT_DIR / "Fig_stageA_pr.png", dpi=300)
# learning curve
fig, ax = plt.subplots(figsize=(5.6, 4.0))
s = np.array(sizes)
ax.errorbar(s, lc["xgb_acc"], yerr=lc["xgb_acc_sd"], color=C[0], lw=2, marker="o", ms=5, capsize=3, label="XGBoost")
ax.errorbar(s, lc["lr_acc"], yerr=lc["lr_acc_sd"], color=C[1], lw=2, marker="s", ms=5, capsize=3, ls="--", label="Logistic regression")
ax.axhline(lc["bayes_acc"], color="#52514e", lw=1.5, ls=":", label="Bayes-optimal ceiling")
ax.axvline(1020, color="#9a9994", lw=1, ls=(0, (2, 2))); ax.text(1080, min(lc["lr_acc"]) - .002, "current\ntraining set", fontsize=8, color="#52514e")
ax.set_xscale("log"); ax.set_xlabel("Training records (log scale)"); ax.set_ylabel("Accuracy on 20,000 fresh records")
ax.legend(fontsize=8, frameon=False, loc="lower right"); fig.tight_layout()
fig.savefig(_OUT_DIR / "Fig_stageA_learning_curve.png", dpi=300)
print(json.dumps({k: OUT[k] for k in ["reproduced_test", "bayes_ceiling_test", "delong", "baselines_test", "fresh_population_20000", "distribution_shift"]}, indent=1))
