#!/usr/bin/env python3
"""
live_loop_v3os.py - copy of live_loop_v3.py for the one-shot GovernanceEngineV3 (a second disposition for
the same component is rejected). Run with V3_ARTIFACT=contracts_artifact_v3os.json. Changes from live_loop_v3.py:
  (1) the object box is bound into the signed input: input hash = SHA-256(image bytes || JSON of the box,
      sorted keys, compact separators). Each verifier receives the image and the box, recomputes the hash
      itself and refuses to sign if it differs from the operator's;
  (2) each verifier recomputes the full decision: it runs Stage B itself on (image, box), then decide() with
      its own label and confidence and the registered material, condition and provenance carried in the
      attestation, and signs only if label, confidence, decision, route and gate outcome all equal the operator's;
  (3) dead band: if any signer's confidence lies within DEAD_BAND of THR (0.55), the component goes to
      MANUAL_REVIEW (route "dead_band") instead of an automatic disposition;
  (4) attacks --tamper-decision (true label kept, decision changed) and --tamper-box (box of a different
      detected object in the same image whose label matches the registered material);
  (5) outputs go to evidence/integration/live_loop_v3os_<label>.json and _components.csv; existing files
      are not overwritten unless --force is given.

Original description of live_loop_v3.py:
live_loop_v3.py - integrated end-to-end run with LIVE models, GovernanceEngineV3 and the published
Stage C rules (stage_c_disposition_v3.py). Stage A is relayed by the manufacturer, Stage C by the recycler;
the input hash (SHA-256 of the image or of the procurement record) and the observation time (when the
image is read at the station) are part of the signed digest. Original description:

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

Usage:  V3_ARTIFACT=contracts_artifact_v3os.json python scripts/live_loop_v3os.py --all-verify --exclude-operator --tamper 0 \
            --label clean --sample "${IBS_SAMPLE}"
"""
from eth_abi import encode as abi_encode
import argparse, csv, hashlib, json, random, statistics, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v3_bench_faults import Chain, Signers, ph_disp, ph_bool_uint, k32, POC  # noqa: E402
import registry_binding_v3 as RB  # noqa: E402  (uses stage_c_disposition_v3)
from registry_binding_v3 import draw, call, decide, CLASSES, THR  # noqa: E402

RPC_W, RPC_R = "http://127.0.0.1:8545", "http://127.0.0.1:8547"
import os
RELEASE_ROOT = Path(os.environ.get("IBS_ROOT", str(HERE.parent)))
YOLO_PATH = Path(os.environ["IBS_YOLO"]) if os.environ.get("IBS_YOLO") else RELEASE_ROOT / "models" / "best_v2.pt"
A_MODEL = Path(os.environ["IBS_XGB"]) if os.environ.get("IBS_XGB") else RELEASE_ROOT / "models" / "xgboost_tuned.joblib"
A_ENC = Path(os.environ["IBS_XGB_ENC"]) if os.environ.get("IBS_XGB_ENC") else RELEASE_ROOT / "models" / "label_encoders.joblib"
A_DATA = Path(os.environ["IBS_STAGE_A_DATA"]) if os.environ.get("IBS_STAGE_A_DATA") else RELEASE_ROOT / "stage_a" / "data" / "ibs_waste_hotspot_dataset.csv"
assert THR == 0.55, "dead band is defined around the 0.55 Stage B threshold"
DEAD_BAND = 0.005
TAMPER_DECISION = {"DISPOSE": "REUSE", "RECYCLE": "REUSE", "REUSE": "DISPOSE", "MANUAL_REVIEW": "REUSE"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def box_dict(b): return {"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])}


def box_list(d): return [d["x1"], d["y1"], d["x2"], d["y2"]]


def input_hash(img, box):
    """SHA-256(image bytes || JSON(box, sorted keys, compact separators)), hex."""
    return hashlib.sha256(Path(img).read_bytes() + json.dumps(box, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def in_dead_band(conf): return conf is not None and abs(conf - THR) <= DEAD_BAND + 1e-12


def gate(label, conf, dead_band):
    if label is None: return "no_detection"
    if dead_band: return "dead_band"
    return "pass" if conf >= THR else "fail"


def decide_full(label, conf, registered, cond, prov, dead_band, yolo_tag):
    """Stage C decision with the dead band; returns (decision, reason, route, gate)."""
    if label is not None and dead_band:
        dec, reason, route = "MANUAL_REVIEW", f"detector confidence {conf:.4f} within {DEAD_BAND} of {THR} (dead band); human check required", "dead_band"
    else:
        dec, reason, route = decide(label, conf, registered, cond, prov)
    return dec, f"{reason[:120]} | stage_b {yolo_tag}", route, gate(label, conf, dead_band)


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

    def detect_all(self, img):
        r = self.m.predict(str(img), conf=0.01, iou=0.7, imgsz=640, verbose=False, device="cpu")[0]
        return [(b, self.names[int(k)], float(c)) for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]

    def detect(self, img, roi, dets=None):
        best = None
        for b, lab, c in (self.detect_all(img) if dets is None else dets):
            if iou(roi, b) >= 0.5 and (best is None or c > best[1]): best = (lab, c)
        return best  # (label, conf) or None


def verifier_observe(v, img, pkg):
    """Round 1: the verifier checks the input hash from the image and box it received and runs Stage B itself."""
    ih = input_hash(img, pkg["box"])
    if ih != pkg["input_hash"]:
        return dict(hash_ok=False, det=None)
    return dict(hash_ok=True, det=v.detect(img, box_list(pkg["box"])))


def verifier_check(obs, pkg, dead_band, yolo_tag):
    """Round 2: the verifier recomputes the full decision and compares it with the operator's claim."""
    if not obs["hash_ok"]:
        return dict(sign=False, why="input_hash_mismatch", label=None, conf=None, decision=None, route=None, gate=None)
    det = obs["det"]; lab, conf = (det if det else (None, 0.0))
    dec, reason, route, g = decide_full(lab, conf, pkg["registered"], pkg["cond"], pkg["prov"], dead_band, yolo_tag)
    why = []
    if lab != pkg["label"]: why.append("label")
    if det is not None and pkg["label"] is not None and abs(conf - pkg["conf"]) >= 1e-3: why.append("conf")
    if dec != pkg["decision"]: why.append("decision")
    if route != pkg["route"]: why.append("route")
    if g != pkg["gate"]: why.append("gate")
    return dict(sign=not why, why="ok" if not why else "mismatch:" + "+".join(why), label=lab, conf=round(conf, 4) if det else None,
                decision=dec, route=route, gate=g)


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
    ap.add_argument("--exclude-operator", action="store_true", help="the operator's signer key does not count on its own channel (V3 channel operators)")
    ap.add_argument("--tamper-match", action="store_true", help="operator alters labels to the registered material on components where the detector disagrees with the registry")
    ap.add_argument("--tamper-decision", action="store_true", help="operator keeps the true label but changes the decision on --tamper N components")
    ap.add_argument("--tamper-box", action="store_true", help="operator submits the box of a different detected object whose label matches the registry, on --tamper N components whose honest route is not 'committed'")
    ap.add_argument("--blind-third", action="store_true", help="operator signs, signer 2 recomputes, signer 3 signs blindly (negative control)")
    ap.add_argument("--n4", action="store_true", help="four signers (adds contractor QC); disposition model hash = pair hash of (Stage B, Stage C)")
    ap.add_argument("--absent", default=None, help="name of a signer that is offline for the whole run (manufacturer, recycler, regulator, contractor)")
    ap.add_argument("--label", required=True, help="output names: live_loop_v3os_<label>.json and live_loop_v3os_<label>_components.csv")
    ap.add_argument("--out", default=str(POC / "evidence" / "integration"), help="output folder (default evidence/integration)")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    a = ap.parse_args()
    if sum([a.tamper_match, a.tamper_decision, a.tamper_box]) > 1: sys.exit("choose at most one of --tamper-match, --tamper-decision, --tamper-box")
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    out_json, out_csv = od / f"live_loop_v3os_{a.label}.json", od / f"live_loop_v3os_{a.label}_components.csv"
    for p in (out_json, out_csv):
        if p.exists() and not a.force: sys.exit(f"ERROR: {p} exists; refusing to overwrite (choose another --label or --out, or use --force)")
    tmode = "decision" if a.tamper_decision else "box" if a.tamper_box else "match" if a.tamper_match else ("label" if a.tamper > 0 else "none")
    sample = Path(a.sample); man = json.loads((sample / "manifest.json").read_text())
    rng = random.Random(11)

    yolo_sha = sha(YOLO_PATH); mhB = k32(b"stage_b:" + bytes.fromhex(yolo_sha)); ytag = yolo_sha[:12]
    mhA = k32(b"stage_a:" + bytes.fromhex(sha(A_MODEL))); mhC = k32(b"stage_c:" + bytes.fromhex(sha(HERE / "stage_c_disposition_v3.py")))
    print("loading models (operator and verifier each load their own copy)")
    nver = (4 if a.n4 else 3) if a.all_verify else (2 if a.n4 and a.blind_third else 1)
    opB, verBs = Detector(YOLO_PATH, yolo_sha), [Detector(YOLO_PATH, yolo_sha) for _ in range(nver)]
    opA, verAs = StageA(), [StageA() for _ in range(nver)]
    rows = list(csv.DictReader(open(A_DATA)))

    ch = Chain(a.backend, RPC_W, RPC_R if a.backend == "besu" else None)
    S = Signers(ch); MANU, RECY, REGU = ch.orgs["manufacturer"], ch.orgs["recycler"], ch.orgs["regulator"]
    if a.n4:
        S.signers = sorted(S.signers + [S.extra], key=lambda x: int(x.address, 16)); S.named["contractor"] = S.extra
    names = {k.address: n for n, k in S.named.items()}
    mhD = k32(abi_encode(["bytes32", "bytes32"], [mhB, mhC])) if a.n4 else mhC   # disposition model hash
    orgs = [MANU, RECY, REGU]
    reg, _ = ch.deploy("ComponentRegistry")
    v2, _ = ch.deploy("GovernanceEngineV3", reg.address, 3600, [o.address for o in orgs], 2,
                      [s.address for s in S.signers], 2, [o.address for o in orgs], [mhA, mhD],
                      [S.op[c].address for c in (1, 2, 3)] if a.exclude_operator else [])
    regR = ch.w3_read.eth.contract(address=reg.address, abi=reg.abi); v2R = ch.w3_read.eth.contract(address=v2.address, abi=v2.abi)
    blind = []
    if a.all_verify:   # each of the three signers is an independent verifier; the operator signs nothing
        op_sign, ver_keys = [], list(S.signers)
        if a.absent:
            ver_keys = [k for k in ver_keys if k.address != S.named[a.absent].address]; verBs, verAs = verBs[:len(ver_keys)], verAs[:len(ver_keys)]
    elif a.blind_third:  # negative control: operator (recycler) signs, manufacturer verifies, regulator signs whatever it is given
        op_sign, ver_keys, blind = [S.named["recycler"]], [S.named["manufacturer"]] + ([S.extra] if a.n4 else []), [S.named["regulator"]]
    else:              # signer 1 is the operator, signer 2 verifies
        op_sign, ver_keys = [S.signers[0]], [S.signers[1]]
    nslot = len(ver_keys)

    tag = f"LIVE{int(time.time())}"; recs = []; n_tampered = 0; pending = 0
    tamper_idx = set(rng.sample(range(len(man)), min(a.tamper, len(man))))
    for i, m in enumerate(man):
        cid = f"{tag}-{i}"; img = sample / "images" / m["image"]; t0 = time.perf_counter()
        subst = rng.random() < a.subst
        registered = rng.choice([c for c in CLASSES if c != m["truth"]]) if subst else m["truth"]
        cond, prov = draw(rng)
        r, _ = ch.send(reg.functions.registerComponent(cid, "Factory-KL-01", registered, prov["componentType"], f"L{i}", prov["shipmentStatus"], ch.deployer.address), MANU)
        assert r.status == 1
        # Stage A (procurement record), recomputed by the verifier before co-signing
        row = rows[rng.randrange(len(rows))]
        hiA, scA = opA.score(row)
        sigA = op_sign + [k for k, v in zip(ver_keys, verAs) if v.score(row) == (hiA, scA)] + blind
        try:
            ihA = k32(json.dumps(row, sort_keys=True).encode())
            rA, _ = ch.send(v2.functions.submitHotspotForecast(cid, hiA, scA, S.att(v2, 1, cid, ph_bool_uint(hiA, scA), mhA, ih=ihA, obs=int(time.time()), signers=sigA)), MANU)
            hot_ok = rA.status == 1
        except Exception:
            hot_ok = False; ch.nonce.pop(MANU.address, None)
        # tag read -> Stage B on (image, box); the box is bound into the input hash
        reg_onchain = call(regR.functions.getComponent(cid))[2]
        true_box = box_dict(m["box"]); obs_time = int(time.time()); t_inf = time.perf_counter()
        op_dets = opB.detect_all(img); det = opB.detect(img, m["box"], op_dets); inf_ms = (time.perf_counter() - t_inf) * 1000
        # honest operator outcome (used to pick tamper-box targets and as the reference for the tamper-decision attack)
        h_db = in_dead_band(det[1]) if det else False
        h_dec, _, h_route, _ = decide_full(det[0] if det else None, det[1] if det else 0.0, reg_onchain, cond, prov, h_db, ytag)
        # alternative box: a different detected object (IoU < 0.5 with the tagged box) whose label equals the registered material
        alts = [(b, lab, c) for b, lab, c in op_dets if iou(m["box"], b) < 0.5 and lab == reg_onchain]
        alt = max(alts, key=lambda x: x[2]) if alts else None
        if i in tamper_idx: pending += 1
        tampered, attack_mounted, attack_note = False, False, ""
        box_sub = true_box; claimed = det
        if a.tamper_match:   # target components whose detection disagrees with the registry
            tampered = det is not None and det[0] != registered and n_tampered < a.tamper
        elif a.tamper_decision:
            tampered = det is not None and pending > 0
        elif a.tamper_box:   # target components whose honest route is not an automatic disposition
            tampered = h_route != "committed" and n_tampered < a.tamper
        else:
            tampered = i in tamper_idx and det is not None
        n_tampered += int(tampered)
        if tampered and a.tamper_decision: pending -= 1
        if tampered:
            if a.tamper_box:
                if alt is not None:
                    box_sub = box_dict(alt[0]); claimed = opB.detect(img, alt[0], op_dets); attack_mounted = True
                    attack_note = f"alt box {[round(x, 1) for x in alt[0]]} label {alt[1]} conf {alt[2]:.4f} iou_with_tag {iou(m['box'], alt[0]):.3f}"
                else:
                    attack_note = "no other detected object with the registered material; attack not mounted"
            elif a.tamper_decision:
                attack_mounted = True
            else:  # operator rewrites the label to the registered material to force a commit
                claimed = (registered if det[0] != registered else rng.choice([c for c in CLASSES if c != det[0]]), 0.95); attack_mounted = True
        in_hash = input_hash(img, box_sub)
        pkg = dict(cid=cid, box=box_sub, input_hash=in_hash, registered=reg_onchain, cond=cond, prov=prov,
                   label=claimed[0] if claimed else None, conf=claimed[1] if claimed else 0.0)
        # round 1: every recomputing verifier checks the input hash and runs Stage B; confidences are shared for the dead band
        obs = [verifier_observe(v, img, pkg) for v in verBs[:nslot]]
        confs = [pkg["conf"]] if pkg["label"] is not None else []
        confs += [o["det"][1] for o in obs if o["hash_ok"] and o["det"]]
        dead_band = any(in_dead_band(c) for c in confs)
        dec, reason, route, g = decide_full(pkg["label"], pkg["conf"], reg_onchain, cond, prov, dead_band, ytag)
        if not (a.tamper_box or a.tamper_match): h_dec, h_route = dec, route   # honest outcome on the true box, all confidences shared
        if tampered and a.tamper_decision:
            attack_note = f"decision {dec} -> {TAMPER_DECISION[dec]}, label {pkg['label']} kept"; dec = TAMPER_DECISION[dec]
        pkg.update(decision=dec, reason=reason, route=route, gate=g)
        # round 2: every recomputing verifier recomputes the full decision
        checks = [verifier_check(o, pkg, dead_band, ytag) for o in obs]
        votes = [c["sign"] for c in checks]
        agree = all(votes)
        signers = op_sign + [k for k, ok in zip(ver_keys, votes) if ok] + blind
        fn = v2.functions.submitDisposition(cid, dec, reason, S.att(v2, 3, cid, ph_disp(dec, reason), mhD, ih=bytes.fromhex(in_hash), obs=obs_time, signers=signers))
        revert = ""
        try:
            rC, _ = ch.send(fn, RECY); written = rC.status == 1
            if not written: revert = "receipt status 0"
        except Exception as e:
            written = False; ch.nonce.pop(RECY.address, None); revert = str(e)[:200]
        total_ms = (time.perf_counter() - t0) * 1000
        # read back from another validator's node only after it has imported the block that holds the write
        t_sync = time.perf_counter()
        if written:
            while ch.w3_read.eth.block_number < rC.blockNumber and time.perf_counter() - t_sync < 30: time.sleep(0.05)
        read_wait_ms = round((time.perf_counter() - t_sync) * 1000, 1)
        onchain = call(v2R.functions.getDisposition(cid)); prov_on = call(v2R.functions.getDispositionProvenance(cid))
        review = "dead_band" if route == "dead_band" else ("disagreement" if not agree else (route if dec == "MANUAL_REVIEW" else ""))
        rec = dict(cid=cid, image=m["image"], truth=m["truth"], registered=registered, substituted=subst,
                   detected=det[0] if det else None, conf=round(det[1], 4) if det else 0.0,
                   operator_label=pkg["label"], operator_conf=round(pkg["conf"], 4), operator_decision=dec, operator_route=route, operator_gate=g,
                   honest_decision=h_dec, honest_route=h_route,
                   tamper_type=tmode if tampered else "", tampered=tampered, attack_mounted=attack_mounted,
                   alt_box_exists=alt is not None, attack_note=attack_note, box_substituted=box_sub != true_box,
                   box=json.dumps(box_sub, sort_keys=True, separators=(",", ":")), input_hash=in_hash,
                   dead_band=dead_band, dead_band_confs=";".join(f"{c:.4f}" for c in confs))
        for j in range(4):
            c = checks[j] if j < nslot else None
            rec.update({f"v{j}_name": names.get(ver_keys[j].address, ver_keys[j].address[:10]) if c else "",
                        f"v{j}_label": c["label"] if c else "", f"v{j}_conf": c["conf"] if c else "", f"v{j}_decision": c["decision"] if c else "",
                        f"v{j}_route": c["route"] if c else "", f"v{j}_gate": c["gate"] if c else "",
                        f"v{j}_verdict": ("sign" if c["sign"] else "refuse") if c else "", f"v{j}_reason": c["why"] if c else ""})
        rec.update(blind_signers=";".join(names.get(k.address, "") for k in blind), verifier_agreed=agree, signatures=len(signers),
                   sent_to_review=review, onchain="accepted" if written else "refused", revert_reason=revert, written=written,
                   onchain_match=bool(onchain[3]) and onchain[0] == dec and onchain[1] == reason and (not written or prov_on[1] == bytes.fromhex(in_hash)),
                   hotspot_written=hot_ok, read_wait_ms=read_wait_ms, inference_ms=round(inf_ms, 1), end_to_end_ms=round(total_ms, 1))
        rec["route"] = route; rec["decision"] = dec
        recs.append(rec)
        print(f"{i:2d} {m['truth']:>12} reg={registered:>12} det={rec['detected']} {rec['conf']:.2f} -> {route:9} {dec:13} "
              f"votes={''.join('S' if v else 'R' for v in votes)} written={written} {'DB' if dead_band else ''} {('TAMPER-' + tmode) if tampered else ''} {attack_note}")

    honest = [r for r in recs if not r["tampered"]]; tam = [r for r in recs if r["tampered"]]
    sh = lambda xs, f: round(sum(map(f, xs)) / max(len(xs), 1), 4)
    cnt = lambda xs, f: sum(1 for r in xs if f(r))
    e2e = [r["end_to_end_ms"] for r in honest] or [0.0]; inf = [r["inference_ms"] for r in recs]
    vreasons = Counter(r[f"v{j}_reason"] for r in recs for j in range(nslot) if r[f"v{j}_verdict"] == "refuse")
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "script": "live_loop_v3os.py", "backend": a.backend,
           "artifact": os.environ.get("V3_ARTIFACT", "contracts_artifact_v3.json"), "argv": sys.argv[1:],
           "n_components": len(recs), "contract": "GovernanceEngineV3 (one disposition per component)", "rules": "stage_c_disposition_v3.py",
           "threshold": THR, "dead_band": DEAD_BAND, "input_hash": "sha256(image bytes || json(box, sort_keys, separators=(',',':')))",
           "substituted_registrations": sum(r["substituted"] for r in recs), "tampered_components": [r["cid"] for r in tam],
           "model_hashes": {"stage_a": sha(A_MODEL), "stage_b": yolo_sha},
           "counts": {"accepted_onchain": cnt(recs, lambda r: r["written"]), "refused_onchain": cnt(recs, lambda r: not r["written"]),
                      "revert_reasons": dict(Counter(r["revert_reason"] for r in recs if not r["written"])),
                      "decisions_accepted": dict(Counter(r["decision"] for r in recs if r["written"])),
                      "routes": dict(Counter(r["route"] for r in recs)),
                      "sent_to_review": dict(Counter(r["sent_to_review"] for r in recs if r["sent_to_review"])),
                      "dead_band": cnt(recs, lambda r: r["dead_band"]),
                      "verifier_refusals": dict(vreasons),
                      "components_with_any_verifier_refusal": cnt(recs, lambda r: not r["verifier_agreed"]),
                      "onchain_matches_offchain": cnt(recs, lambda r: r["onchain_match"]),
                      "alt_box_exists_all_components": cnt(recs, lambda r: r["alt_box_exists"]),
                      "alt_box_exists_honest_not_committed": cnt(recs, lambda r: r["alt_box_exists"] and r["honest_route"] != "committed"),
                      "honest_not_committed": cnt(recs, lambda r: r["honest_route"] != "committed")},
           "honest": {"n": len(honest), "verifier_agreed": sh(honest, lambda r: r["verifier_agreed"]),
                      "written": sh(honest, lambda r: r["written"]), "onchain_matches_offchain": sh(honest, lambda r: r["onchain_match"]),
                      "hotspot_written": sh(recs, lambda r: r["hotspot_written"]),
                      "routes": {k: sh(honest, lambda r, k=k: r["route"] == k) for k in ["committed", "low_conf", "mismatch", "missed", "dead_band"]},
                      "committed_wrong_material": sh([r for r in honest if r["route"] == "committed"], lambda r: r["detected"] != r["truth"]),
                      "substituted_caught": sh([r for r in honest if r["substituted"]], lambda r: r["route"] != "committed")},
           "tampered": {"type": tmode, "n_targeted": len(tam), "n_mounted": cnt(tam, lambda r: r["attack_mounted"]),
                        "n_not_mountable": cnt(tam, lambda r: not r["attack_mounted"]),
                        "n_refused_by_at_least_one_verifier": cnt(tam, lambda r: r["attack_mounted"] and not r["verifier_agreed"]),
                        "n_refused_by_all_verifiers": cnt(tam, lambda r: r["attack_mounted"] and nslot > 0 and all(r[f"v{j}_verdict"] == "refuse" for j in range(nslot))),
                        "n_submitted": cnt(tam, lambda r: r["attack_mounted"]),
                        "n_accepted_onchain": cnt(tam, lambda r: r["attack_mounted"] and r["written"]),
                        "n_accepted_with_changed_outcome": cnt(tam, lambda r: r["attack_mounted"] and r["written"] and r["decision"] != r["honest_decision"]),
                        "verifier_refused": sh(tam, lambda r: not r["verifier_agreed"]), "rejected_by_contract": sh(tam, lambda r: not r["written"])},
           "latency_ms": {"inference_cpu_median": round(statistics.median(inf), 1),
                          "end_to_end_median": round(statistics.median(e2e), 1), "end_to_end_p95": round(sorted(e2e)[int(.95 * (len(e2e) - 1))], 1)}}
    out["mode"] = ("all three signers recompute; operator only relays" if a.all_verify else "negative control: operator + blind third signer" if a.blind_third else "operator signs, one verifier recomputes")
    out["exclude_operator"] = a.exclude_operator; out["tamper_match"] = a.tamper_match; out["tamper_decision"] = a.tamper_decision; out["tamper_box"] = a.tamper_box
    out["n_signers"] = len(S.signers); out["absent_signer"] = a.absent; out["disposition_model_hash"] = "pair(stage_b, stage_c)" if a.n4 else "stage_c"
    out["tampered_committed_wrong_material"] = sum(1 for r in recs if r["tampered"] and r["written"] and r["route"] == "committed")
    with open(out_json, "w" if a.force else "x") as f: f.write(json.dumps(out, indent=2))
    with open(out_csv, "w" if a.force else "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    print(json.dumps(out, indent=1)); print("saved", out_json, out_csv)


if __name__ == "__main__":
    main()
