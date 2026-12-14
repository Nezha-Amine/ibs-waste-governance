"""Bootstrap intervals for Table 5 (thresholds 0.55, 0.70, 0.86, 0.88), seed-1 model, test split.
Same procedure as the round 8 notebook: 1,000 resamples of test images, numpy default_rng(0).
Usage (from the repository root): python scripts/table5_bootstrap.py [FOLDER] [--out PATH] [--force]
"""
import numpy as np, pandas as pd, json, sys, os, argparse
ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", default="stage_b/outputs/round8", help="folder with objects_test.csv and preds_test.csv")
ap.add_argument("--out", default=None, help="output JSON path (default <folder>/table5_bootstrap_070_088.json)")
ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
a = ap.parse_args()
D=a.folder
OUT = a.out or D+'/table5_bootstrap_070_088.json'
# refuse to replace a shipped results file unless --force is given
if os.path.exists(OUT) and not a.force:
    sys.exit(f"ERROR: {os.path.abspath(OUT)} already exists; refusing to overwrite (use --force, or --out for a new path)")
obj=pd.read_csv(f'{D}/objects_test.csv'); pred=pd.read_csv(f'{D}/preds_test.csv')
def at(obj, pred, t):
    det = obj['pred'].notna(); auto = det & (obj['conf'] >= t)
    p = pred[pred['conf'] >= t]
    return dict(coverage=auto.mean(), accuracy=(obj.loc[auto,'pred']==obj.loc[auto,'truth']).mean(),
                record_precision=(p['kind']=='correct').mean() if len(p) else np.nan)
def boot(obj, pred, t, B=1000, seed=0):
    rng = np.random.default_rng(seed); ims = obj['image'].unique()
    go = {k: g for k, g in obj.groupby('image')}; gp = {k: g for k, g in pred.groupby('image')}
    vals = []
    for _ in range(B):
        s = rng.choice(ims, len(ims), replace=True)
        o = pd.concat([go[i] for i in s]); p = pd.concat([gp[i] for i in s if i in gp])
        r = at(o, p, t); vals.append([r['coverage'], r['accuracy'], r['record_precision']])
    lo, hi = np.percentile(np.array(vals), [2.5, 97.5], axis=0)
    return {k: [round(float(a),4), round(float(b),4)] for k, a, b in zip(['coverage','accuracy','record_precision'], lo, hi)}
out={}
for t in [0.55,0.86,0.70,0.88]:
    out[str(t)]={'test':{k:round(float(v),4) for k,v in at(obj,pred,t).items()},'test_bootstrap_95ci':boot(obj,pred,t)}
print(json.dumps(out,indent=1))
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump({'source':'stage_b/outputs/round8/objects_test.csv, preds_test.csv (seed-1 model)','method':'same bootstrap as the round 8 notebook: 1,000 resamples of test images, numpy default_rng(0), percentile 95% interval, run separately for each threshold','results':out},open(OUT,'w'),indent=1)
