"""Stage B: confidence thresholds by selection with guaranteed risk (SGR-style).

Uses the seed-1 detections already saved by stage_b_val_threshold.ipynb, so no GPU
or retraining is needed. Run from the repository root:

    python stage_b/stage_b_sgr_thresholds.py

Method. For each candidate threshold t on the grid 0.05, 0.06, ..., 0.95, the
detected validation objects with confidence >= t are the automatically decided
ones, and their selective risk is the share whose predicted material is wrong.
A one-sided Clopper-Pearson upper bound on that risk is computed at confidence
1 - delta/m, where m is the number of candidate thresholds (Bonferroni
correction over the whole scan). The selected threshold is the lowest t whose
bound is at most the target risk. This scans every candidate, unlike the binary
search of Geifman and El-Yaniv (2017), so the correction covers all 91 tests.
The bound treats objects as independent; objects in one image are not, so the
bound is nominal.

Outputs: stage_b/outputs/stage_b_val/sgr_summary.json (or --out PATH; refuses to overwrite unless --force is given)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'stage_b' / 'outputs' / 'stage_b_val'
OUT = D / 'sgr_summary.json'

DELTA = 0.05
TARGET_RISKS = (0.10, 0.05)
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
NEAR_DUP_HAMMING = 6  # same rule as stage_b_val_threshold.ipynb


def at(obj, pred, t):
    """Same measures as stage_b_val_threshold.ipynb."""
    det = obj['pred'].notna()
    auto = det & (obj['conf'] >= t)
    err = det & (obj['pred'] != obj['truth'])
    p = pred[pred['conf'] >= t]
    return dict(t=round(float(t), 2), coverage=auto.mean(),
                accuracy=(obj.loc[auto, 'pred'] == obj.loc[auto, 'truth']).mean(),
                missed=(~det).mean(), deferred=(det & (obj['conf'] < t)).mean(),
                errors_intercepted=(err & (obj['conf'] < t)).sum() / max(err.sum(), 1),
                records=len(p),
                record_precision=(p['kind'] == 'correct').mean() if len(p) else np.nan)


def boot(obj, pred, t, B=1000, seed=0):
    """Image-level bootstrap, same as stage_b_val_threshold.ipynb."""
    rng = np.random.default_rng(seed)
    ims = obj['image'].unique()
    go = {k: g for k, g in obj.groupby('image')}
    gp = {k: g for k, g in pred.groupby('image')}
    vals = []
    for _ in range(B):
        s = rng.choice(ims, len(ims), replace=True)
        o = pd.concat([go[i] for i in s])
        p = pd.concat([gp[i] for i in s if i in gp])
        r = at(o, p, t)
        vals.append([r['coverage'], r['accuracy'], r['record_precision']])
    lo, hi = np.percentile(np.array(vals), [2.5, 97.5], axis=0)
    return {k: [round(float(a), 4), round(float(b), 4)]
            for k, a, b in zip(['coverage', 'accuracy', 'record_precision'], lo, hi)}


def cp_upper(k, n, conf):
    """One-sided Clopper-Pearson upper bound on a binomial proportion."""
    if n == 0:
        return 1.0
    if k == n:
        return 1.0
    return float(beta.ppf(conf, k + 1, n - k))


def rounded(d):
    return {a: (round(float(b), 4) if isinstance(b, (float, np.floating)) else b) for a, b in d.items()}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output JSON path (default stage_b/outputs/stage_b_val/sgr_summary.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()
    if args.out:
        OUT = Path(args.out).resolve()
    # refuse to replace a shipped results file unless --force is given
    if OUT.exists() and not args.force:
        sys.exit(f"ERROR: {OUT} already exists; refusing to overwrite (use --force, or --out for a new path)")
    obj_val = pd.read_csv(D / 'objects_val.csv')
    obj_test = pd.read_csv(D / 'objects_test.csv')
    pred_test = pd.read_csv(D / 'preds_test.csv')
    leak = pd.read_csv(D / 'leakage_phash.csv')
    dups = set(leak.loc[leak['hamming'] <= NEAR_DUP_HAMMING, 'test_image'])

    m = len(GRID)
    conf = 1 - DELTA / m
    det = obj_val['pred'].notna()
    scan = []
    for t in GRID:
        a = det & (obj_val['conf'] >= t)
        n = int(a.sum())
        k = int((obj_val.loc[a, 'pred'] != obj_val.loc[a, 'truth']).sum())
        scan.append(dict(t=float(t), n=n, errors=k, risk=k / n if n else None, upper=cp_upper(k, n, conf)))

    out = {'method': 'lowest threshold whose one-sided Clopper-Pearson upper bound on the validation '
                     'selective risk is at most the target; Bonferroni over all candidates',
           'delta': DELTA, 'candidates': m, 'grid': [float(GRID[0]), float(GRID[-1]), 0.01],
           'near_duplicate_rule': f'test images with pHash Hamming distance <= {NEAR_DUP_HAMMING} to a training image',
           'near_duplicate_test_images': len(dups), 'selected': {}}
    o2 = obj_test[~obj_test['image'].isin(dups)]
    p2 = pred_test[~pred_test['image'].isin(dups)]
    for risk in TARGET_RISKS:
        row = next((r for r in scan if r['n'] > 0 and r['upper'] <= risk), None)
        if row is None:
            out['selected'][f'risk_{risk}'] = None
            continue
        t = row['t']
        out['selected'][f'risk_{risk}'] = {
            'threshold': t,
            'validation': {'objects_decided': row['n'], 'errors': row['errors'],
                           'risk': round(row['risk'], 4), 'upper_bound': round(row['upper'], 4)},
            'test': rounded(at(obj_test, pred_test, t)),
            'test_bootstrap_95ci': boot(obj_test, pred_test, t),
            'test_without_near_duplicates': rounded(at(o2, p2, t)),
        }
    out['scan'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in scan]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out['selected'].items():
        if v:
            print(k, 'threshold', v['threshold'], 'val risk', v['validation']['risk'],
                  'bound', v['validation']['upper_bound'], '| test', {a: v['test'][a] for a in ('coverage', 'accuracy', 'record_precision')},
                  v['test_bootstrap_95ci'], '| w/o near-dup acc', v['test_without_near_duplicates']['accuracy'])
    print('wrote', OUT)


if __name__ == '__main__':
    main()
