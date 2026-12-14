#!/usr/bin/env python3
"""
registry_binding_v3.py - registry-mismatch run with GovernanceEngineV3 and the published Stage C rules
(stage_c_disposition_v3.py). Same sample and random draws as registry_binding.py (seed 7).
Relayers rotate across the three organizations; the input hash and observation time are signed.

Each sampled CODD test object (real detector output from matched_objects_seed1.csv) stands for one
tagged component. The component is registered on chain with a declared material: the true material
for most components, and a different material for a share of them (a substituted or mislabelled
component). At the sorting point the pipeline reads the tag, reads the registered material back from
the REGULATOR node, and applies Stage C:
  no detection             -> MANUAL_REVIEW (missed)
  confidence < 0.55        -> MANUAL_REVIEW (low confidence)
  detected != registered   -> MANUAL_REVIEW (registry mismatch)
  otherwise                -> Stage C disposition (reuse / recycle / dispose)
Every decision is written through GovernanceEngineV2 with a 2-of-3 attestation, read back from the
regulator node and compared with the off-chain decision.

Usage (Besu network running):  python scripts/registry_binding_v3.py --n 200 --subst 0.2
"""
import argparse, csv, json, random, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v3_bench_faults import Chain, Signers, ph_disp, k32, POC  # noqa: E402
from stage_c_disposition_v3 import decide_disposition, lookup_recovery_value  # noqa: E402
import hashlib

RPC_W, RPC_R = "http://127.0.0.1:8545", "http://127.0.0.1:8547"
TO_C = {"general_w": "general", "gypsum_board": "gypsum"}
CLASSES = ["brick", "concrete", "foam", "general_w", "gypsum_board", "pipes", "plastic", "stone", "tile", "wood"]
SHIP = ["manufactured", "surplus", "in_storage", "installed", "on_site", "demolished", "contaminated"]
CTYPE = ["facade_panel", "floor_cassette", "structural_beam", "wall_panel", "connection_hardware", "pipe_run", "insulation_batt"]
THR = 0.55


def draw(rng):  # same condition / provenance distributions as the paper's Stage C evaluation
    cond = rng.betavariate(5.0, 1.8)
    ship = rng.choice(["manufactured", "surplus", "in_storage", "unused"]) if rng.random() < 0.72 else rng.choice(SHIP)
    return cond, {"shipmentStatus": ship, "componentType": rng.choice(CTYPE), "age_days": rng.randint(5, 6000)}


def call(fn, tries=6):
    for i in range(tries):
        try:
            return fn.call()
        except Exception as e:  # Besu occasionally returns a transient "Internal error"
            if i == tries - 1: raise
            time.sleep(0.3 * (i + 1))


def send_window(ch, fns, accts, window=4):
    """Send transactions in small windows (Besu admits only a few pending tx per account)."""
    out = []
    for i in range(0, len(fns), window):
        hs = []
        for fn, acct in zip(fns[i:i + window], accts[i:i + window]):
            for attempt in range(4):
                try:
                    tx = {"from": acct.address, "nonce": ch.next_nonce(acct), "chainId": ch.chain_id,
                          "gas": int(fn.estimate_gas({"from": acct.address}) * 1.2) + 50_000}
                    if ch.gas_price is not None: tx["gasPrice"] = ch.gas_price
                    raw = acct.sign_transaction(fn.build_transaction(tx)).raw_transaction
                    hs.append((ch.w3.eth.send_raw_transaction(raw), time.perf_counter())); break
                except Exception as e:
                    ch.nonce.pop(acct.address, None)  # re-read the nonce and retry
                    if attempt == 3: raise
                    time.sleep(1.0)
        for h, t0 in hs:
            r = ch.w3.eth.wait_for_transaction_receipt(h, timeout=180, poll_latency=0.05)
            out.append((r, (time.perf_counter() - t0) * 1000))
    return out


def decide(det, conf, registered, cond, prov):
    if not det:
        return "MANUAL_REVIEW", "no detection matched the tag read; human check required", "missed"
    if conf < THR:
        return "MANUAL_REVIEW", f"detector confidence {conf:.2f} below {THR}", "low_conf"
    if det != registered:
        return "MANUAL_REVIEW", f"registry mismatch: registered {registered}, detected {det} ({conf:.2f})", "mismatch"
    m = TO_C.get(det, det)
    d = decide_disposition(m, cond, conf, lookup_recovery_value(m), prov)
    return d["decision"], d["reason"][:180], "committed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--subst", type=float, default=0.2)
    ap.add_argument("--backend", default="besu", choices=["besu", "tester"])
    ap.add_argument("--csv", default=str(HERE.parent / "stage_b" / "outputs" / "v2_three_seeds" / "matched_objects_seed1.csv"))
    ap.add_argument("--out", default=str(POC / "evidence" / "integration"), help="output folder (default evidence/integration)")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    a = ap.parse_args()
    stem = "registry_binding_v3b"
    # refuse to replace shipped evidence files unless --force is given
    od = Path(a.out)
    if not od.is_absolute():
        od = POC / od
    for p in (od / f"{stem}.json", od / f"{stem}_components.csv"):
        if p.exists() and not a.force:
            sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new folder)")
    rows = list(csv.DictReader(open(a.csv)))
    rng = random.Random(7); sample = rng.sample(rows, a.n)

    ch = Chain(a.backend, RPC_W, RPC_R if a.backend == "besu" else None)
    S = Signers(ch); orgs = [ch.orgs["manufacturer"], ch.orgs["recycler"], ch.orgs["regulator"]]
    mhC = k32(b"stage_c:" + bytes.fromhex(hashlib.sha256((HERE / "stage_c_disposition_v3.py").read_bytes()).hexdigest()))
    reg, _ = ch.deploy("ComponentRegistry")
    v2, _ = ch.deploy("GovernanceEngineV3", reg.address, 3600, [o.address for o in orgs], 2,
                      [s.address for s in S.signers], 2, [o.address for o in orgs], [mhC],
                      [S.op[c].address for c in (1, 2, 3)])
    regR = ch.w3_read.eth.contract(address=reg.address, abi=reg.abi); v2R = ch.w3_read.eth.contract(address=v2.address, abi=v2.abi)

    tag = f"RB{int(time.time())}"; comps = []
    for i, o in enumerate(sample):
        truth = o["truth"]; pred = o["pred"] if o["pred"] not in ("", "nan", "None") else None
        conf = float(o["conf"]) if pred else 0.0
        subst = rng.random() < a.subst
        registered = rng.choice([c for c in CLASSES if c != truth]) if subst else truth
        cond, prov = draw(rng)
        comps.append(dict(cid=f"{tag}-{i}", truth=truth, pred=pred, conf=conf, registered=registered, substituted=subst, cond=cond, prov=prov))

    print(f"registering {a.n} components ({sum(c['substituted'] for c in comps)} with a wrong declared material)")
    t0 = time.time()
    rs = send_window(ch, [reg.functions.registerComponent(c["cid"], "Factory-KL-01", c["registered"], c["prov"]["componentType"], "L1",
                                                          c["prov"]["shipmentStatus"], ch.deployer.address) for c in comps], [ch.deployer] * len(comps))
    assert all(r.status == 1 for r, _ in rs)

    fns = []
    for c in comps:
        onchain = call(regR.functions.getComponent(c["cid"]))  # registered material read from the regulator node
        c["registered_onchain"] = onchain[2]
        c["decision"], c["reason"], c["route"] = decide(c["pred"], c["conf"], c["registered_onchain"], c["cond"], c["prov"])
        ih = k32(f"codd-test-object:{c['truth']}:{c['cid']}".encode())   # stands for the hash of the station image
        fns.append(v2.functions.submitDisposition(c["cid"], c["decision"], c["reason"],
                   S.att(v2, 3, c["cid"], ph_disp(c["decision"], c["reason"]), mhC, ih=ih, obs=int(time.time()))))
    print("writing", len(fns), "signed decisions (relayers rotate across the three organizations)")
    rs = send_window(ch, fns, [orgs[i % 3] for i in range(len(fns))])
    lat = [ms for _, ms in rs]; ok = sum(r.status == 1 for r, _ in rs)
    agree = 0
    for c in comps:
        d = call(v2R.functions.getDisposition(c["cid"]))
        agree += int(d[0] == c["decision"] and d[1] == c["reason"] and d[3])
    elapsed = time.time() - t0

    def share(xs, f): return round(sum(map(f, xs)) / max(len(xs), 1), 4)
    good = [c for c in comps if not c["substituted"]]; bad = [c for c in comps if c["substituted"]]
    com = lambda xs: [c for c in xs if c["route"] == "committed"]
    # baseline: the same decisions without the registry check (detected material trusted when confident)
    base_com = [c for c in comps if c["pred"] and c["conf"] >= THR]
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "n_components": a.n, "substituted": len(bad),
        "threshold": THR, "tx_ok": f"{ok} of {len(rs)}", "onchain_matches_offchain": f"{agree} of {a.n}",
        "write_latency_ms": {"median": round(statistics.median(lat), 1), "p95": round(sorted(lat)[int(.95 * (len(lat) - 1))], 1)},
        "elapsed_s": round(elapsed, 1), "contract": "GovernanceEngineV3", "rules": "stage_c_disposition_v3.py",
        "decisions_committed": {d: sum(1 for c in comps if c["route"] == "committed" and c["decision"] == d) for d in ["REUSE", "RECYCLE", "DISPOSE"]},
        "routes_all": {r: share(comps, lambda c, r=r: c["route"] == r) for r in ["committed", "low_conf", "mismatch", "missed"]},
        "correct_registration": {
            "n": len(good), "committed": share(good, lambda c: c["route"] == "committed"),
            "mismatch_review": share(good, lambda c: c["route"] == "mismatch"),
            "committed_wrong_material": share(com(good), lambda c: c["pred"] != c["truth"])},
        "substituted_registration": {
            "n": len(bad), "caught_to_review": share(bad, lambda c: c["route"] != "committed"),
            "caught_by_mismatch_rule": share(bad, lambda c: c["route"] == "mismatch"),
            "committed": share(bad, lambda c: c["route"] == "committed")},
        "with_registry_check": {"committed_share": share(comps, lambda c: c["route"] == "committed"),
                                "committed_wrong_material": share(com(comps), lambda c: c["pred"] != c["truth"]),
                                "committed_with_wrong_registry": share(com(comps), lambda c: c["substituted"])},
        "without_registry_check": {"committed_share": round(len(base_com) / a.n, 4),
                                   "committed_wrong_material": share(base_com, lambda c: c["pred"] != c["truth"]),
                                   "committed_with_wrong_registry": share(base_com, lambda c: c["substituted"])},
    }
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{stem}.json").write_text(json.dumps(out, indent=2))
    with open(od / f"{stem}_components.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cid", "truth", "pred", "conf", "registered", "substituted", "route", "decision"])
        w.writeheader(); [w.writerow({k: c[k] for k in w.fieldnames}) for c in comps]
    print(json.dumps(out, indent=1)); print("saved", od / f"{stem}.json")


if __name__ == "__main__":
    main()
