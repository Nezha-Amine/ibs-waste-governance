#!/usr/bin/env python3
"""
throughput_faults.py - (1) multi-sender throughput and (2) validator crash-fault tolerance on the 4-node Besu QBFT network.
Run from the repository root with the network running and the .venv active:
    python scripts/throughput_faults.py [--throughput-only | --faults-only] [--out PATH] [--force]
(1) S senders each own a fresh ComponentRegistry and register components concurrently, so throughput is not
    limited by Besu's per-sender pool window. Same operation and gas as the paper's registerComponent benchmark.
(2) QBFT with n = 4 validators tolerates f = 1 crashed validator (n >= 3f + 1). The script stops one validator,
    then two, then restarts them, and measures block production, write latency and recovery.
Output: evidence/ledger/throughput_faults_besu.json (or the path given with --out)
Options:
    --throughput-only  run only part (1); no validator is stopped
    --out PATH         write the output JSON to PATH instead of the default path
    --force            overwrite the output file if it already exists
"""
import json, statistics, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import requests
from eth_account import Account
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_bench_faults import Chain, ART, POC, summarize  # noqa: E402

FAULTS_ONLY = "--faults-only" in sys.argv
THROUGHPUT_ONLY = "--throughput-only" in sys.argv
if FAULTS_ONLY and THROUGHPUT_ONLY:
    sys.exit("--faults-only and --throughput-only cannot be combined")
OUT_PATH = None
if "--out" in sys.argv:
    _i = sys.argv.index("--out")
    if _i + 1 >= len(sys.argv):
        sys.exit("--out needs a file path")
    OUT_PATH = Path(sys.argv[_i + 1]).resolve()
# refuse to replace an existing output file unless --force is given
_target = OUT_PATH if OUT_PATH is not None else POC / "evidence" / "ledger" / "throughput_faults_besu.json"
if _target.exists() and "--force" not in sys.argv:
    sys.exit(f"ERROR: {_target} already exists; refusing to overwrite (use --force, or --out for a new path)")
S = 40          # concurrent senders
PER = 10        # registrations per sender (400 in total)
WINDOW = 4      # nonces in flight per sender (Besu default pool window per account is small)
RPCS = {"ibs-bootnode": "http://127.0.0.1:8546", "ibs-manufacturer": "http://127.0.0.1:8545",
        "ibs-recycler": "http://127.0.0.1:8548", "ibs-regulator": "http://127.0.0.1:8547"}

def rpc(url, m, p=None, timeout=10):
    try: return requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": m, "params": p or []}, timeout=timeout).json().get("result")
    except Exception: return None
def height(url="http://127.0.0.1:8545"):
    r = rpc(url, "eth_blockNumber"); return int(r, 16) if r else None
def docker(*a):
    r = subprocess.run(["docker", *a], capture_output=True, text=True); print("   docker", " ".join(a), "->", (r.stdout or r.stderr).strip()[:80]); return r.returncode == 0

ch = Chain("besu", RPCS["ibs-manufacturer"], RPCS["ibs-regulator"]); w3 = ch.w3
abi, byte = ART["contracts"]["ComponentRegistry"]["abi"], ART["contracts"]["ComponentRegistry"]["bytecode"]
out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "chain_id": ch.chain_id, "senders": S, "per_sender": PER}

def signed(acct, nonce, fn_or_ctor, gas):
    tx = fn_or_ctor.build_transaction({"from": acct.address, "nonce": nonce, "chainId": ch.chain_id, "gasPrice": 0, "gas": gas})
    return acct.sign_transaction(tx).raw_transaction

# ------------------------------------------------ (1) multi-sender throughput
if FAULTS_ONLY:
    _prev = POC / "evidence" / "ledger" / "throughput_faults_besu.json"
    if not _prev.exists():  # the release keeps the last saved run as faults_rep5.json
        _prev = POC / "evidence" / "ledger" / "faults_rep5.json"
    prev = json.loads(_prev.read_text())
print(f"(1) multi-sender throughput: {S} senders x {PER} registerComponent" + (" (reusing saved result, deploying one registry only)" if FAULTS_ONLY else ""))
from eth_utils import keccak
senders = [Account.from_key(keccak(text=f"ibs-load-sender-{i}")) for i in range(S)]
C = w3.eth.contract(abi=abi, bytecode=byte)
def send_retry(a, build):
    # send with the chain's own nonce; on 'nonce too low' re-read it and retry (Besu's pending count can lag)
    for _ in range(5):
        try:
            h = w3.eth.send_raw_transaction(build(nonce[a.address])); nonce[a.address] += 1; return h
        except Exception as e:
            if "nonce too low" not in str(e).lower() and "known transaction" not in str(e).lower(): raise
            time.sleep(1); nonce[a.address] = w3.eth.get_transaction_count(a.address, "latest")
    raise RuntimeError("could not send for " + a.address)
nonce = {a.address: w3.eth.get_transaction_count(a.address, "latest") for a in senders}
print(f"   sender nonces before deploy: min {min(nonce.values())}, max {max(nonce.values())}")
if FAULTS_ONLY: senders = senders[:1]
hs = [send_retry(a, lambda n, a=a: signed(a, n, C.constructor(), 6_000_000)) for a in senders]
regs = [w3.eth.contract(address=w3.eth.wait_for_transaction_receipt(h, timeout=300).contractAddress, abi=abi) for h in hs]
tag = f"T{int(time.time())}"
receipts = []; t0 = time.perf_counter(); b0 = height()
for start in (range(0, PER, WINDOW) if not FAULTS_ONLY else []):
    hs = []
    for a in senders: nonce[a.address] = w3.eth.get_transaction_count(a.address, "latest")   # all earlier txs are mined
    for i, (a, reg) in enumerate(zip(senders, regs)):
        for j in range(start, min(start + WINDOW, PER)):
            fn = reg.functions.registerComponent(f"{tag}-{i}-{j}", "Factory-KL-01", "Reinforced Concrete", "wall_panel", f"L{j}-S{i}", "manufactured", a.address)
            hs.append(send_retry(a, lambda n, a=a, fn=fn: signed(a, n, fn, 400_000)))
    receipts += [w3.eth.wait_for_transaction_receipt(h, timeout=600, poll_latency=0.2) for h in hs]
if FAULTS_ONLY:
    out["throughput"] = prev["throughput"]
else:
    dt = time.perf_counter() - t0
    blocks = sorted({r.blockNumber for r in receipts}); per_block = [sum(1 for r in receipts if r.blockNumber == b) for b in blocks]
    out["throughput"] = {"n_tx": len(receipts), "all_success": all(r.status == 1 for r in receipts), "wall_s": round(dt, 2),
                         "tx_per_s": round(len(receipts) / dt, 2), "blocks_used": len(blocks), "block_span": blocks[-1] - blocks[0] + 1,
                         "mean_tx_per_block": round(statistics.mean(per_block), 1), "max_tx_in_one_block": max(per_block),
                         "gas_per_tx_mean": round(statistics.mean(r.gasUsed for r in receipts), 1),
                         "max_gas_in_one_block": max(sum(r.gasUsed for r in receipts if r.blockNumber == b) for b in blocks)}
print("  ", out["throughput"])

def save(result):
    if OUT_PATH is not None:
        p = OUT_PATH
    else:
        p = POC / "evidence" / "ledger" / "throughput_faults_besu.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str)); print("saved", p)

if THROUGHPUT_ONLY:
    out["mode"] = "throughput_only"
    save(out)
    sys.exit(0)

# ------------------------------------------------ (2) crash-fault tolerance
reg0 = regs[0]; a0 = senders[0]
def writes(n, label, timeout=60):
    ms, ok, lost = [], 0, 0
    for i in range(n):
        fn = reg0.functions.registerComponent(f"{tag}-F-{label}-{i}", "Factory-KL-01", "Reinforced Concrete", "wall_panel", "L0", "manufactured", a0.address)
        nonce[a0.address] = max(nonce[a0.address], w3.eth.get_transaction_count(a0.address, "latest"))
        t = time.perf_counter(); h = send_retry(a0, lambda n, fn=fn: signed(a0, n, fn, 400_000))
        try:
            r = w3.eth.wait_for_transaction_receipt(h, timeout=timeout, poll_latency=0.1); ms.append((time.perf_counter() - t) * 1000); ok += r.status == 1
        except Exception:
            lost += 1; break
    d = summarize(ms) if ms else {}; d.update({"confirmed": ok, "not_confirmed_within_s": timeout if lost else None}); return d
def block_rate(seconds=30):
    h0 = height(); time.sleep(seconds); h1 = height(); return {"blocks_in_window": (h1 - h0) if None not in (h0, h1) else None, "window_s": seconds}

faults = {}
print("(2) crash-fault tolerance (QBFT, n = 4, f = 1)")
faults["all_4_up"] = {**block_rate(), "writes": writes(15, "up4")}; print("   4/4 up:", faults["all_4_up"]["blocks_in_window"], "blocks/30 s")
docker("stop", "ibs-recycler"); time.sleep(10)
faults["3_of_4_up"] = {**block_rate(), "writes": writes(15, "up3")}; print("   3/4 up:", faults["3_of_4_up"]["blocks_in_window"], "blocks/30 s")
docker("stop", "ibs-regulator"); time.sleep(10)
h_before = height(); br = block_rate(45)
stalled = writes(1, "up2", timeout=45)
faults["2_of_4_up"] = {**br, "height_before": h_before, "write_confirmed": stalled["confirmed"] == 1}
print("   2/4 up:", br["blocks_in_window"], "blocks/45 s, write confirmed:", faults["2_of_4_up"]["write_confirmed"])
t_restart = time.perf_counter(); docker("start", "ibs-regulator"); docker("start", "ibs-recycler")
h_stall = faults["2_of_4_up"]["height_before"]; resumed = None; trace = []
print("   waiting for block production to resume (up to 15 min)...")
for k in range(900):
    time.sleep(1); h = height()
    if k % 15 == 0: trace.append({"t_s": k, **{n: height(u) for n, u in RPCS.items()}}); print("    t =", k, "s", trace[-1])
    if h is not None and h > h_stall + 1: resumed = round(time.perf_counter() - t_restart, 1); break
print("   blocks resumed after", resumed, "s")
stalled_mined = None
try: stalled_mined = w3.eth.get_transaction_count(a0.address, "latest") >= nonce[a0.address]
except Exception: pass
for _ in range(60):   # wait until every node answers and has caught up
    hs = {n: height(u) for n, u in RPCS.items()}
    if None not in hs.values() and max(hs.values()) - min(hs.values()) <= 2: break
    time.sleep(5)
common = min(v for v in hs.values() if v is not None) - 2
hashes = {n: (rpc(u, "eth_getBlockByNumber", [hex(common), False], timeout=30) or {}).get("hash") for n, u in RPCS.items()}
faults["recovery"] = {"seconds_until_blocks_resume_after_restart": resumed, "trace": trace, "stalled_write_mined_after_recovery": stalled_mined,
                      "heights": hs, "common_height_checked": common, "hashes": hashes,
                      "all_nodes_same_hash": len(set(hashes.values())) == 1 and None not in hashes.values(),
                      "writes_after_recovery": writes(10, "rec")}
print("   recovery:", resumed, "s; nodes agree:", faults["recovery"]["all_nodes_same_hash"])
out["crash_faults"] = faults
save(out)
