import sys, random, json, importlib.util, pandas as pd, numpy as np
import argparse, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="evidence/stage_c/stage_c_live_detector_v3.json", help="output JSON path (default evidence/stage_c/stage_c_live_detector_v3.json)")
ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
a = ap.parse_args()
# refuse to replace a shipped evidence file unless --force is given
if os.path.exists(a.out) and not a.force:
    sys.exit(f"ERROR: {os.path.abspath(a.out)} already exists; refusing to overwrite (use --force, or --out for a new path)")
def load(path, name):
    # load a rule module from a file path
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
TO_C = {'general_w':'general','gypsum_board':'gypsum'}
SHIP = ['manufactured','surplus','in_storage','installed','on_site','demolished','contaminated']
CTYPE = ['facade_panel','floor_cassette','structural_beam','wall_panel','connection_hardware','pipe_run','insulation_batt']
def draw(rng):
    cond = rng.betavariate(5.0, 1.8)
    ship = rng.choice(['manufactured','surplus','in_storage','unused']) if rng.random() < 0.72 else rng.choice(SHIP)
    return cond, {'shipmentStatus': ship, 'componentType': rng.choice(CTYPE), 'age_days': rng.randint(5, 6000)}
def run(SC, thr=0.55):
    out = {}
    for s in [0,1,2]:
        d = pd.read_csv(f'stage_b/outputs/v2_three_seeds/matched_objects_seed{s}.csv'); rng = random.Random(1000+s); rows=[]
        for _, o in d.iterrows():
            for k in range(5):
                cond, prov = draw(rng); gm = TO_C.get(o['truth'], o['truth'])
                ref = SC.decide_disposition(gm, cond, 1.0, SC.lookup_recovery_value(gm), prov)['decision']
                if pd.isna(o['pred']): live = 'MISSED'
                else:
                    pm = TO_C.get(o['pred'], o['pred']); c = o['conf']
                    live = 'MANUAL_REVIEW' if c < thr else SC.decide_disposition(pm, cond, c, SC.lookup_recovery_value(pm), prov)['decision']
                rows.append((o['truth'], o['pred'], ref, live))
        df = pd.DataFrame(rows, columns=['truth','pred','ref','live']); auto = df[~df.live.isin(['MANUAL_REVIEW','MISSED'])]
        out[s] = dict(n=len(df), missed=(df.live=='MISSED').mean(), review=(df.live=='MANUAL_REVIEW').mean(),
                      agree=(auto.live==auto.ref).mean(), mat=(auto.pred==auto.truth).mean(),
                      split={k: (auto.live==k).mean() for k in ['REUSE','RECYCLE','DISPOSE']},
                      reuse_ineligible=((auto.live=='REUSE') & auto.pred.isin(['foam','plastic','general_w'])).mean())
    m = lambda key: (np.mean([out[s][key] for s in out]), np.std([out[s][key] for s in out], ddof=1))
    return {k: [round(100*x,2) for x in m(k)] for k in ['missed','review','agree','mat','reuse_ineligible']}, {s: {k: round(100*v,1) for k, v in out[s]['split'].items()} for s in out}

# Stage C with live detector outputs (paper Section 6.3), current rule set.
SC = load('stage_c/stage_c_disposition_v3.py', 'stage_c_v3')
res = {}
for thr in (0.55, 0.86):
    summary, split = run(SC, thr)
    res[str(thr)] = {'mean_sd_percent': summary, 'committed_split_by_seed_percent': {str(k): v for k, v in split.items()}}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
