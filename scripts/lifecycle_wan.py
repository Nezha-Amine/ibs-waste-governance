#!/usr/bin/env python3
"""
lifecycle_wan.py - full component lifecycle on the Besu network, provenance reconstruction by a
regulator, and cross-node history agreement (Nov 2026 revision).

For each of --n components it records, on fresh contract instances:
  register -> 4 custody/status updates (dispatched, delivered, installed, decommissioned)
  -> hotspot forecast (V2, signed) -> disposition (V2, signed) -> compliance certificate.
It measures the latency of every event and the total lifecycle time, then a regulator node
reconstructs each component's full provenance from event logs alone (eth_getLogs filtered by the
component's indexed topic) and checks it is complete and in order. Finally, block hashes at 30
heights are compared across all four nodes.

Run with run_wan_experiments.sh to repeat the measurement under 0, 50 and 100 ms of added
network delay between validators (Linux netem applied inside each container).
Usage: python scripts/lifecycle_wan.py --n 30 --label delay0
"""
import argparse, json, random, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
from web3 import Web3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_bench_faults import Chain, V2Signer, ph_bool_uint, ph_disp, file_model_hash, MODEL_FILES, k32, POC  # noqa: E402

RPCS = {"bootnode": "http://127.0.0.1:8546", "manufacturer": "http://127.0.0.1:8545",
        "recycler": "http://127.0.0.1:8548", "regulator": "http://127.0.0.1:8547"}
STEPS = ["dispatched", "delivered", "installed", "decommissioned"]


def summ(ms):
    ms = sorted(ms)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 1), "p95_ms": round(ms[int(.95 * (len(ms) - 1))], 1),
            "mean_ms": round(statistics.mean(ms), 1)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); ap.add_argument("--label", default="delay0"); ap.add_argument("--backend", default="besu", choices=["besu","tester"])
    ap.add_argument("--out", default=None, help="output JSON path (default evidence/ledger/lifecycle_<label>.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    # refuse to replace a shipped evidence file unless --force is given
    p = Path(a.out) if a.out else POC / "evidence" / "ledger" / f"lifecycle_{a.label}.json"
    if not p.is_absolute():
        p = POC / p
    if p.exists() and not a.force:
        sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new path)")
    ch = Chain(a.backend, RPCS["manufacturer"], RPCS["regulator"] if a.backend == "besu" else None)
    reg, _ = ch.deploy("ComponentRegistry")
    v2, _ = ch.deploy("GovernanceEngineV2", reg.address, 3600)
    cert, _ = ch.deploy("ComplianceCertificate", v2.address)
    ch.send(v2.functions.setOracle(ch.deployer.address), ch.deployer)
    S = V2Signer(ch, v2)
    for s in S.signers: ch.send(v2.functions.setSigner(s.address, True), ch.deployer)
    ch.send(v2.functions.setThreshold(2), ch.deployer)
    mhA, _ = file_model_hash(MODEL_FILES["stage_a"], "stage_a"); mhC = k32(b"stage_c:stage_c_disposition.py")
    for mh in (mhA, mhC): ch.send(v2.functions.setModelApproval(mh, True), ch.deployer)
    custodians = [ch.deployer.address, ch.attacker.address, ch.deployer.address, ch.attacker.address]

    tag = f"LC{int(time.time())}"; lat = {k: [] for k in ["register", *STEPS, "hotspot", "disposition", "certificate"]}
    totals = []; start_block = ch.w3.eth.block_number
    print(f"[{a.label}] lifecycle for {a.n} components")
    for i in range(a.n):
        cid = f"{tag}-{i}"; t_start = time.perf_counter()
        r, t = ch.send(reg.functions.registerComponent(cid, "Factory-KL-01", "Precast concrete", "wall_panel", f"L{i}", "manufactured", ch.deployer.address), ch.deployer)
        assert r.status == 1; lat["register"].append(t)
        for s, who in zip(STEPS, custodians):
            r, t = ch.send(reg.functions.updateStatus(cid, s, who), ch.deployer); assert r.status == 1; lat[s].append(t)
        r, t = ch.send(v2.functions.submitHotspotForecast(cid, True, 90, S.att(1, cid, ph_bool_uint(True, 90), mhA)), ch.deployer); assert r.status == 1; lat["hotspot"].append(t)
        dec, rs = "RECYCLE", "condition 0.41; concrete recovery value 0.73"
        r, t = ch.send(v2.functions.submitDisposition(cid, dec, rs, S.att(3, cid, ph_disp(dec, rs), mhC)), ch.deployer); assert r.status == 1; lat["disposition"].append(t)
        r, t = ch.send(cert.functions.issueCertificate(cid), ch.deployer); assert r.status == 1; lat["certificate"].append(t)
        totals.append((time.perf_counter() - t_start) * 1000)
    end_block = ch.w3.eth.block_number

    # provenance reconstruction by the regulator from logs only
    rw = ch.w3_read
    regR = rw.eth.contract(address=reg.address, abi=reg.abi); v2R = rw.eth.contract(address=v2.address, abi=v2.abi)
    certR = rw.eth.contract(address=cert.address, abi=cert.abi)
    rec_ms, complete = [], 0
    for i in range(a.n):
        cid = f"{tag}-{i}"; topic = "0x" + Web3.keccak(text=cid).hex().removeprefix("0x")
        t0 = time.perf_counter()
        logs = rw.eth.get_logs({"fromBlock": start_block, "toBlock": end_block,
                                "address": [reg.address, v2.address, cert.address], "topics": [None, topic]})
        rec_ms.append((time.perf_counter() - t0) * 1000)
        names = []
        for lg in sorted(logs, key=lambda x: (x["blockNumber"], x["logIndex"])):
            for c in (regR, v2R, certR):
                for ev in c.events:
                    try:
                        d = ev().process_log(lg); names.append(d.event + (":" + d.args.newStatus if d.event == "StatusUpdated" else "")); break
                    except Exception:
                        continue
                else:
                    continue
                break
        expected = ["ComponentRegistered"] + [f"StatusUpdated:{s}" for s in STEPS] + ["ERPNotification", "DispositionRecorded", "CertificateIssued"]
        complete += int(names == expected)
        if i == 0: print("  provenance of", cid, "->", names)

    # cross-node agreement on history
    if a.backend == "besu":
        nodes = {k: Web3(Web3.HTTPProvider(u)) for k, u in RPCS.items()}
        from web3.middleware import ExtraDataToPOAMiddleware
        for w in nodes.values(): w.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
        head = min(w.eth.block_number for w in nodes.values())
        heights = sorted(random.Random(7).sample(range(max(1, start_block - 500), head + 1), 30))
        agree = sum(len({w.eth.get_block(h).hash for w in nodes.values()}) == 1 for h in heights)
    else:
        heights, agree = [], 0

    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "label": a.label, "n_components": a.n,
           "event_latency": {k: summ(v) for k, v in lat.items()}, "lifecycle_total": summ(totals),
           "provenance_reconstruction_regulator": {**summ(rec_ms), "complete_and_ordered": f"{complete} of {a.n}"},
           "cross_node_block_hash_agreement": f"{agree} of {len(heights)} heights",
           "blocks_used": end_block - start_block}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1)); print("saved", p)


if __name__ == "__main__":
    main()
