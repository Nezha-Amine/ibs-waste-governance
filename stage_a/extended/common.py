import sys, random, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
STAGE_A = HERE.parent
sys.path.insert(0, str(STAGE_A))
import layer2a_dataset_builder as B
TARGET="high_waste_flag"
DROP=["component_id","project_id","supplier_id","delivery_date","waste_rate","waste_kg","contamination_level","disposition","waste_cause","is_damaged","is_surplus"]
DATA=str(STAGE_A / "data" / "ibs_waste_hotspot_dataset.csv")
CT={c["name"]:c for c in B.COMPONENT_TYPES}
SEAS={"Spring":1.0,"Summer":0.95,"Autumn":1.05,"Winter":1.15}
def bayes_p(df):
    lo=df.component_type.map(lambda n:CT[n]["waste_rate_range"][0]).values
    hi=df.component_type.map(lambda n:CT[n]["waste_rate_range"][1]).values
    m=(1+(1-df.supplier_quality_score.values)*2)*(1+df.delivery_distance_km.values/5000*0.3)*df.season.map(SEAS).values*(1+df.batch_size.values/50*0.1)*(1-df.prefab_rate_pct.values/100*0.2)
    return np.clip((hi-0.02/m)/(hi-lo),0,1)
def gen(n, seed):
    random.seed(seed); recs=[]; projs=[]
    while len(recs)<n:
        p=B.generate_project(); k=random.randint(20,80)
        for i in range(k): recs.append(B.generate_component_record(p,i+1))
    return pd.DataFrame(recs[:n])
CATS=None
def encode(df, ref):
    X=df.drop(columns=[c for c in DROP+[TARGET] if c in df.columns]).copy()
    for c in X.columns:
        if X[c].dtype==object or pd.api.types.is_string_dtype(X[c]):
            classes=sorted(set(ref[c].astype(str)))
            mp={v:i for i,v in enumerate(classes)}
            X[c]=X[c].astype(str).map(mp).fillna(-1).astype(int)
    return X
