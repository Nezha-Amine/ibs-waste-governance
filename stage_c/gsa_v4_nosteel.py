"""Variance-based (Sobol) global sensitivity analysis of the Stage C disposition split.
Inputs: the unvalidated condition assumption and the four tuned rule thresholds.
Uses the unchanged stage_c_disposition.py; component draws follow test_stage_c.py."""
import sys, json, random, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage_c_disposition_v3 as SC
from SALib.sample import sobol as ssample
from SALib.analyze import sobol as sanalyze
MATERIALS = [m for m in SC.RECOVERY_VALUE if m != 'steel']   # no steel class in the detector: steel always goes to review (R1)
SHIP_ALL = ["manufactured","surplus","in_storage","installed","on_site","demolished","contaminated"]
CTYPE = ["facade_panel","floor_cassette","structural_beam","wall_panel","connection_hardware","pipe_run","insulation_batt"]
problem = {"num_vars": 7,
  "names": ["condition_mean","condition_concentration","p_favourable_provenance",
            "REUSE_CONDITION_MIN","PROVENANCE_REUSE_MIN","RECYCLE_RECOVERY_MIN","DISPOSE_CONDITION_MAX"],
  "bounds": [[0.55,0.85],[4.0,12.0],[0.40,0.90],[0.48,0.68],[0.30,0.50],[0.45,0.65],[0.22,0.42]]}
BASE = dict(REUSE_CONDITION_MIN=SC.REUSE_CONDITION_MIN, PROVENANCE_REUSE_MIN=SC.PROVENANCE_REUSE_MIN,
            RECYCLE_RECOVERY_MIN=SC.RECYCLE_RECOVERY_MIN, DISPOSE_CONDITION_MAX=SC.DISPOSE_CONDITION_MAX)
import os; NC = int(os.environ.get('NC','800'))
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None, help="output JSON path (default stage_c/stage_c_gsa_v4_nosteel_<NC>.json)")
ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
_a = ap.parse_args()
OUT = Path(_a.out) if _a.out else HERE / ('stage_c_gsa_v4_nosteel_'+str(NC)+'.json')
# refuse to replace a shipped results file unless --force is given
if OUT.exists() and not _a.force:
    sys.exit(f"ERROR: {OUT.resolve()} already exists; refusing to overwrite (use --force, or --out for a new path)")
def evaluate(x, seed=7):
    m, k, pf, rc, pr, rr, dc = x
    SC.REUSE_CONDITION_MIN, SC.PROVENANCE_REUSE_MIN, SC.RECYCLE_RECOVERY_MIN, SC.DISPOSE_CONDITION_MAX = rc, pr, rr, dc
    rng = random.Random(seed); a, b = m*k, (1-m)*k; cnt = {"REUSE":0,"RECYCLE":0,"DISPOSE":0}
    for i in range(NC):
        mat = MATERIALS[i % len(MATERIALS)]
        cond = rng.betavariate(a, b)
        ship = rng.choice(["manufactured","surplus","in_storage","unused"]) if rng.random() < pf else rng.choice(SHIP_ALL)
        prov = {"shipmentStatus": ship, "componentType": rng.choice(CTYPE), "age_days": rng.randint(5, 6000)}
        d = SC.decide_disposition(mat, cond, 0.9, SC.lookup_recovery_value(mat), prov)["decision"]
        cnt[d] += 1
    return [cnt[c]/NC*100 for c in ("REUSE","RECYCLE","DISPOSE")]
X = ssample.sample(problem, 256, calc_second_order=False, seed=11)
Y = np.array([evaluate(x) for x in X])
res = {"problem": problem, "n_model_runs": int(len(X)), "components_per_run": NC, "outputs": {}}
for j, nm in enumerate(["reuse_pct","recycle_pct","dispose_pct"]):
    S = sanalyze.analyze(problem, Y[:,j], calc_second_order=False, seed=11)
    res["outputs"][nm] = {"range_over_samples": [round(float(Y[:,j].min()),1), round(float(Y[:,j].max()),1)],
        "p5_p95": [round(float(np.percentile(Y[:,j],5)),1), round(float(np.percentile(Y[:,j],95)),1)],
        "mean": round(float(Y[:,j].mean()),1),
        "S1": dict(zip(problem["names"], np.round(S["S1"],3).tolist())),
        "ST": dict(zip(problem["names"], np.round(S["ST"],3).tolist())),
        "ST_conf": dict(zip(problem["names"], np.round(S["ST_conf"],3).tolist()))}
for k,v in BASE.items(): setattr(SC,k,v)
res["at_tuned_defaults"] = dict(zip(["reuse_pct","recycle_pct","dispose_pct"], [round(v,1) for v in evaluate([5/6.8,6.8,0.72,*BASE.values()])]))
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT,'w'), indent=1)
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk in ('range_over_samples','p5_p95','ST')} for k,v in res['outputs'].items()}, indent=1)); print(res['at_tuned_defaults'])
