import pandas as pd, numpy as np, json
import argparse, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="evidence/integration/registry_substitution_offline.json", help="output JSON path (default evidence/integration/registry_substitution_offline.json)")
ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
a = ap.parse_args()
# refuse to replace a shipped evidence file unless --force is given
if os.path.exists(a.out) and not a.force:
    sys.exit(f"ERROR: {os.path.abspath(a.out)} already exists; refusing to overwrite (use --force, or --out for a new path)")
CL=['brick','concrete','foam','general_w','gypsum_board','pipes','plastic','stone','tile','wood']
MIN=['concrete','brick','tile','gypsum_board','stone']   # mineral materials of IBS components
res={}
def run(mode,rate):
    acc=[]
    for s in [0,1,2]:
        d=pd.read_csv(f'stage_b/outputs/v2_three_seeds/matched_objects_seed{s}.csv')
        if mode=='ibs_plausible': d=d[d.truth.isin(MIN)].reset_index(drop=True)
        wrong=d[(d.pred.notna())&(d.pred!=d.truth)]
        look={t:(wrong[wrong.truth==t].pred.value_counts().index[0] if (wrong.truth==t).any() else None) for t in CL}
        rng=np.random.default_rng(100+s)
        for rep in range(100):
            sub=rng.random(len(d))<rate; reg=d.truth.values.copy()
            for i in np.where(sub)[0]:
                t=d.truth.iat[i]
                if mode=='lookalike' and look[t]: reg[i]=look[t]
                elif mode=='ibs_plausible': reg[i]=rng.choice([c for c in MIN if c!=t])
                else: reg[i]=rng.choice([c for c in CL if c!=t])
            det=d.pred.notna().values&(d.conf.values>=0.55)
            com_w=det&(d.pred.values==reg); n=max(sub.sum(),1)
            acc.append(dict(stopped=1-(com_w&sub).sum()/n,
                            by_R0=((~det)&sub).sum()/n, by_R2=(det&(d.pred.values!=reg)&sub).sum()/n,
                            committed=(com_w&sub).sum()/n,
                            correct_to_review=((~com_w)&det&(~sub)).sum()/max((det&~sub).sum(),1)))
    return {k:round(100*v,2) for k,v in pd.DataFrame(acc).mean().items()}
for mode in ['random','lookalike','ibs_plausible']:
    for rate in [0.01,0.05,0.10,0.20,0.30]:
        res[f'{mode}_{rate}']=run(mode,rate); print(mode,rate,res[f'{mode}_{rate}'])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res,open(a.out,'w'),indent=1)
