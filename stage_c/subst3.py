from pathlib import Path
import pandas as pd, numpy as np, json
import argparse, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="subst_mineral_extra.json", help="output JSON path (default subst_mineral_extra.json)")
ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
a = ap.parse_args()
# refuse to replace a shipped results file unless --force is given
if os.path.exists(a.out) and not a.force:
    sys.exit(f"ERROR: {os.path.abspath(a.out)} already exists; refusing to overwrite (use --force, or --out for a new path)")
MIN=['concrete','brick','tile','gypsum_board','stone']
out={}
for rate in [0.01,0.05,0.10,0.20,0.30]:
    acc=[]
    for s in [0,1,2]:
        d=pd.read_csv(str(Path(__file__).resolve().parent.parent / 'stage_b' / 'outputs' / 'v2_three_seeds' / f'matched_objects_seed{s}.csv')); d=d[d.truth.isin(MIN)].reset_index(drop=True)
        rng=np.random.default_rng(100+s)
        for rep in range(100):
            sub=rng.random(len(d))<rate; reg=d.truth.values.copy()
            for i in np.where(sub)[0]:
                t=d.truth.iat[i]; reg[i]=rng.choice([c for c in MIN if c!=t])
            det=d.pred.notna().values&(d.conf.values>=0.55)
            com=det&(d.pred.values==reg)
            acc.append(dict(wrong_reg=(com&sub).sum()/max(com.sum(),1), coverage=com.sum()/len(d), coverage_nocheck=det.sum()/len(d), n=len(d)))
    out[rate]={k:round(100*v,2) if k!='n' else v for k,v in pd.DataFrame(acc).mean().items()}
    print(rate,out[rate])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out,open(a.out,'w'),indent=1)
