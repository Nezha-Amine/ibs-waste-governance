#!/usr/bin/env python3
"""
live_loop.py - integrated end-to-end run with LIVE models, from image and tag read to an on-chain
record, with signers that recompute the output before signing (Dec 2026 revision).

For each of the 40 sample images exported by the Kaggle notebook (stage_b_val.zip -> live_sample/):
  1. the component is registered on chain (declared material = true material, or a wrong one for
     a share of components, to exercise the registry-mismatch rule);
  2. Stage A: the real XGBoost model scores a procurement record; signer 2 re-runs the same model on
     the same record and co-signs only if the score is identical; the forecast is written via V2;
  3. tag read + Stage B: the real YOLOv8n model runs on the image; the detection over the tagged
     component's region is taken; signer 2 loads its OWN copy of the model file, checks its SHA-256
     against the approved hash, re-runs inference on the same image (checked by SHA-256) and co-signs
     only if label and confidence agree;
  4. Stage C reads the registered material back from the regulator node and decides (mismatch ->
     review); the decision, input hash and model hashes are signed and written via V2;
  5. tamper test: for some components the operator changes the detected label before signing;
     signer 2 refuses, and the operator's single-signature submission must be rejected by V2.
Everything written on chain is read back from the regulator node and compared with the off-chain values.

Usage:  python scripts/live_loop.py --sample "${IBS_SAMPLE}"
"""
import argparse, csv, hashlib, json, random, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v2_bench_faults import Chain, V2Signer, ph_disp, ph_bool_uint, k32, POC  # noqa: E402
from stage_c_disposition import decide_disposition, lookup_recovery_value  # noqa: E402
from registry_binding import draw, call, decide, CLASSES, THR  # noqa: E402

RPC_W, RPC_R = "http://127.0.0.1:8545", "http://127.0.0.1:8547"
import os
RELEASE_ROOT = Path(os.environ.get("IBS_ROOT", str(HERE.parent)))
YOLO_PATH = Path(os.environ["IBS_YOLO"]) if os.environ.get("IBS_YOLO") else RELEASE_ROOT / "models" / "best_v2.pt"
A_MODEL = Path(os.environ["IBS_XGB"]) if os.environ.get("IBS_XGB") else RELEASE_ROOT / "models" / "xgboost_tuned.joblib"
A_ENC = Path(os.environ["IBS_XGB_ENC"]) if os.environ.get("IBS_XGB_ENC") else RELEASE_ROOT / "models" / "label_encoders.joblib"
A_DATA = Path(os.environ["IBS_STAGE_A_DATA"]) if os.environ.get("IBS_STAGE_A_DATA") else RELEASE_ROOT / "stage_a" / "data" / "ibs_waste_hotspot_dataset.csv"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


class Detector:
    """One party's own copy of the Stage B model; refuses to run if the file hash is not the approved one."""
    def __init__(self, path, approved_sha):
        from ultralytics import YOLO
        if sha(path) != approved_sha: raise RuntimeError("model file does not match the approved hash")
        self.m = YOLO(str(path)); self.names = self.m.names

    def detect(self, img, roi):
        r = self.m.predict(str(img), conf=0.01, iou=0.7, imgsz=640, verbose=False, device="cpu")[0]
        best = None
        for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            if iou(roi, b) >= 0.5 and (best is None or c > best[1]): best = (self.names[int(k)], float(c))
        return best  # (label, conf) or None


class StageA:
    def __init__(self):
        import joblib
        self.m = joblib.load(A_MODEL); self.enc = joblib.load(A_ENC); self.cols = list(self.m.feature_names_in_)

    def score(self, row):
        import numpy as np
        x = []
        for c in self.cols:
            v = row[c]
            if c in self.enc:
                mp = self.enc[c]; mp = mp if isinstance(mp, dict) else {k: i for i, k in enumerate(getattr(mp, "classes_", []))}
                x.append(mp.get(v, mp.get(str(v), -1)))
            else:
                x.append(float(v))
        p = float(self.m.predict_proba(np.array([x], dtype=float))[0][1])
        return p >= 0.5, int(round(p * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--subst", type=float, default=0.2); ap.add_argument("--tamper", type=int, default=5)
    ap.add_argument("--backend", default="besu", choices=["besu", "tester"])
    ap.add_argument("--all-verify", action="store_true", help="every signer recomputes; the operator only relays")
    ap.add_argument("--blind-third", action="store_true", help="operator signs, signer 2 recomputes, signer 3 signs blindly (negative control)")
    ap.add_argument("--out", default=str(POC / "evidence" / "integration"), help="output folder (default evidence/integration)")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    a = ap.parse_args()
    # refuse to replace shipped evidence files unless --force is given
    od = Path(a.out)
    if not od.is_absolute():
        od = POC / od
    stem = "live_loop_allverify" if a.all_verify else "live_loop_blindthird" if a.blind_third else "live_loop"
    for p in (od / f"{stem}.json", od / f"{stem}_components.csv"):
        if p.exists() and not a.force:
            sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new folder)")
    sample = Path(a.sample); man = json.loads((sample / "manifest.json").read_text())
    rng = random.Random(11)

    yolo_sha = sha(YOLO_PATH); mhB = k32(b"stage_b:" + bytes.fromhex(yolo_sha))
    mhA = k32(b"stage_a:" + bytes.fromhex(sha(A_MODEL))); mhC = k32(b"stage_c:" + bytes.fromhex(sha(HERE / "stage_c_disposition.py")))
    print("loading models (operator and verifier each load their own copy)")
    nver = 3 if a.all_verify else 1
    opB, verBs = Detector(YOLO_PATH, yolo_sha), [Detector(YOLO_PATH, yolo_sha) for _ in range(nver)]
    opA, verAs = StageA(), [StageA() for _ in range(nver)]
    rows = list(csv.DictReader(open(A_DATA)))

    ch = Chain(a.backend, RPC_W, RPC_R if a.backend == "besu" else None)
    reg, _ = ch.deploy("ComponentRegistry"); v2, _ = ch.deploy("GovernanceEngineV2", reg.address, 3600)
    ch.send(v2.functions.setOracle(ch.deployer.address), ch.deployer)
    S = V2Signer(ch, v2)
    for s in S.signers: ch.send(v2.functions.setSigner(s.address, True), ch.deployer)
    ch.send(v2.functions.setThreshold(2), ch.deployer)
    for mh in (mhA, mhC): ch.send(v2.functions.setModelApproval(mh, True), ch.deployer)
    regR = ch.w3_read.eth.contract(address=reg.address, abi=reg.abi); v2R = ch.w3_read.eth.contract(address=v2.address, abi=v2.abi)
    blind = []
    if a.all_verify:   # each of the three signers is an independent verifier; the operator signs nothing
        op_sign, ver_keys = [], list(S.signers)
    elif a.blind_third:  # negative control: operator signs, signer 2 verifies, signer 3 signs whatever it is given
        op_sign, ver_keys, blind = [S.signers[0]], [S.signers[1]], [S.signers[2]]
    else:              # signer 1 is the operator, signer 2 verifies
        op_sign, ver_keys = [S.signers[0]], [S.signers[1]]

    tag = f"LIVE{int(time.time())}"; recs = []
    tamper_idx = set(rng.sample(range(len(man)), min(a.tamper, len(man))))
    for i, m in enumerate(man):
        cid = f"{tag}-{i}"; img = sample / "images" / m["image"]; t0 = time.perf_counter()
        subst = rng.random() < a.subst
        registered = rng.choice([c for c in CLASSES if c != m["truth"]]) if subst else m["truth"]
        cond, prov = draw(rng)
        r, _ = ch.send(reg.functions.registerComponent(cid, "Factory-KL-01", registered, prov["componentType"], f"L{i}", prov["shipmentStatus"], ch.deployer.address), ch.deployer)
        assert r.status == 1
        # Stage A (procurement record), recomputed by the verifier before co-signing
        row = rows[rng.randrange(len(rows))]
        hiA, scA = opA.score(row)
        sigA = op_sign + [k for k, v in zip(ver_keys, verAs) if v.score(row) == (hiA, scA)] + blind
        try:
            rA, _ = ch.send(v2.functions.submitHotspotForecast(cid, hiA, scA, S.att(1, cid, ph_bool_uint(hiA, scA), mhA, signers=sigA)), ch.deployer)
            hot_ok = rA.status == 1
        except Exception:
            hot_ok = False; ch.nonce.pop(ch.deployer.address, None)
        # tag read -> Stage B on the image, recomputed by the verifier
        in_sha = sha(img); t_inf = time.perf_counter()
        det = opB.detect(img, m["box"]); inf_ms = (time.perf_counter() - t_inf) * 1000
        claimed = det
        tampered = i in tamper_idx and det is not None
        if tampered:  # operator rewrites the label to the registered material to force a commit
            claimed = (registered if det[0] != registered else rng.choice([c for c in CLASSES if c != det[0]]), 0.95)
        assert sha(img) == in_sha  # verifier receives the same input
        def same(v): return (claimed is None and v is None) or (claimed is not None and v is not None and claimed[0] == v[0] and abs(claimed[1] - v[1]) < 1e-3)
        votes = [same(v.detect(img, m["box"])) for v in verBs]
        agree = all(votes)
        reg_onchain = call(regR.functions.getComponent(cid))[2]
        pred, conf = (claimed if claimed else (None, 0.0))
        dec, reason, route = decide(pred, conf, reg_onchain, cond, prov)
        reason = f"{reason[:120]} | input sha256 {in_sha[:16]} | stage_b {yolo_sha[:12]}"
        signers = op_sign + [k for k, ok in zip(ver_keys, votes) if ok] + blind
        fn = v2.functions.submitDisposition(cid, dec, reason, S.att(3, cid, ph_disp(dec, reason), mhC, signers=signers))
        try:
            rC, _ = ch.send(fn, ch.deployer); written = rC.status == 1
        except Exception as e:
            written = False; ch.nonce.pop(ch.deployer.address, None)
        total_ms = (time.perf_counter() - t0) * 1000
        onchain = call(v2R.functions.getDisposition(cid))
        recs.append(dict(cid=cid, image=m["image"], truth=m["truth"], registered=registered, substituted=subst, detected=det[0] if det else None,
                         conf=round(det[1], 4) if det else 0.0, tampered=tampered, verifier_agreed=agree, signatures=len(signers), route=route, decision=dec,
                         written=written, onchain_match=bool(onchain[3]) and onchain[0] == dec and onchain[1] == reason,
                         hotspot_written=hot_ok, inference_ms=round(inf_ms, 1), end_to_end_ms=round(total_ms, 1)))
        print(f"{i:2d} {m['truth']:>12} reg={registered:>12} det={recs[-1]['detected']} {recs[-1]['conf']:.2f} -> {route:9} {dec:13} written={written} {'TAMPER' if tampered else ''}")

    honest = [r for r in recs if not r["tampered"]]; tam = [r for r in recs if r["tampered"]]
    sh = lambda xs, f: round(sum(map(f, xs)) / max(len(xs), 1), 4)
    e2e = [r["end_to_end_ms"] for r in honest]; inf = [r["inference_ms"] for r in recs]
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "n_components": len(recs),
           "model_hashes": {"stage_a": sha(A_MODEL), "stage_b": yolo_sha},
           "honest": {"n": len(honest), "verifier_agreed": sh(honest, lambda r: r["verifier_agreed"]),
                      "written": sh(honest, lambda r: r["written"]), "onchain_matches_offchain": sh(honest, lambda r: r["onchain_match"]),
                      "hotspot_written": sh(recs, lambda r: r["hotspot_written"]),
                      "routes": {k: sh(honest, lambda r, k=k: r["route"] == k) for k in ["committed", "low_conf", "mismatch", "missed"]},
                      "committed_wrong_material": sh([r for r in honest if r["route"] == "committed"], lambda r: r["detected"] != r["truth"]),
                      "substituted_caught": sh([r for r in honest if r["substituted"]], lambda r: r["route"] != "committed")},
           "tampered": {"n": len(tam), "verifier_refused": sh(tam, lambda r: not r["verifier_agreed"]), "rejected_by_contract": sh(tam, lambda r: not r["written"])},
           "latency_ms": {"inference_cpu_median": round(statistics.median(inf), 1),
                          "end_to_end_median": round(statistics.median(e2e), 1), "end_to_end_p95": round(sorted(e2e)[int(.95 * (len(e2e) - 1))], 1)}}
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{stem}.json").write_text(json.dumps(out, indent=2))
    with open(od / f"{stem}_components.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    out["mode"] = "all three signers recompute; operator only relays" if a.all_verify else "negative control: operator + blind third signer" if a.blind_third else "operator signs, one verifier recomputes"
    print(json.dumps(out, indent=1)); print("saved", od)


if __name__ == "__main__":
    main()
