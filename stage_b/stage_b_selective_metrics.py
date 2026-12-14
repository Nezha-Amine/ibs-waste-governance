"""Selective-automation summary for the three-seed Stage B run.

Reads stage_b/outputs/v2_three_seeds/matched_objects_seed{0,1,2}.csv and reports, per seed
and as mean and standard deviation over seeds:
  missed            share of test objects with no matched detection
  accuracy          material accuracy of matched detections without a threshold
                    (matching floor: confidence at least 0.01)
  error             1 - accuracy
  confidence_auc    ROC AUC of confidence for separating correct from wrong labels
  aurc              area under the risk-coverage curve (mean selective risk over all
                    coverage levels, detections ranked by confidence)

Usage, from the repository root:
  python stage_b/stage_b_selective_metrics.py
Writes evidence/stage_b/selective_metrics.json (or --out PATH; refuses to overwrite unless --force is given)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "stage_b" / "outputs" / "v2_three_seeds"
OUT = ROOT / "evidence" / "stage_b" / "selective_metrics.json"


def roc_auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def seed_metrics(path):
    d = pd.read_csv(path)
    det = d[d["pred"].notna()]
    correct = (det["pred"] == det["truth"]).astype(int).to_numpy()
    conf = det["conf"].to_numpy()
    ranked = correct[np.argsort(-conf, kind="stable")]
    risk = 1 - np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    acc = float(correct.mean())
    return {
        "objects": int(len(d)),
        "missed": float(d["pred"].isna().mean()),
        "accuracy": acc,
        "error": 1 - acc,
        "confidence_auc": roc_auc(correct, conf),
        "aurc": float(risk.mean()),
    }


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output JSON path (default evidence/stage_b/selective_metrics.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out).resolve()
    # refuse to replace a shipped results file unless --force is given
    if OUT.exists() and not args.force:
        sys.exit(f"ERROR: {OUT} already exists; refusing to overwrite (use --force, or --out for a new path)")
    per_seed = {s: seed_metrics(SRC / f"matched_objects_seed{s}.csv") for s in (0, 1, 2)}
    keys = ["missed", "accuracy", "error", "confidence_auc", "aurc"]
    summary = {}
    for k in keys:
        v = np.array([per_seed[s][k] for s in per_seed])
        summary[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
    out = {"source": "stage_b/outputs/v2_three_seeds/matched_objects_seed{0,1,2}.csv",
           "per_seed": per_seed, "mean_sd_over_seeds": summary}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
