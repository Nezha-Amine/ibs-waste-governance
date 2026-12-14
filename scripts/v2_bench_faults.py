#!/usr/bin/env python3
"""
v2_bench_faults.py - blockchain benchmark and oracle fault-injection tests (Nov 2026 revision).

Runs against either
  --backend besu    the 4-node Besu QBFT network (default RPC http://127.0.0.1:8545), or
  --backend tester  an in-memory EVM (eth-tester), used only to check logic and gas.

It deploys FRESH copies of all contracts from contracts_artifact.json (compiled with the same
settings as the original deploy scripts: solc 0.8.20, optimizer 200, evmVersion berlin), so the
existing deployments and their evidence files are not touched.

What it measures
  1. Latency (submit -> receipt) and gas for every write operation, n per operation
     (default n = 100): registerComponent, V1 x3 channels, V2 x3 channels, issueCertificate.
  2. Read latency for getComponent, n = 10 x n, on the manufacturer node and, on Besu,
     cross-node on the regulator node (8547).
  3. Burst throughput: 200 pre-signed transactions sent at once, for V1 and V2.
  4. Fault-injection matrix for the four oracle failure modes (and three extra checks),
     each run against V1 (current contract) and V2 (hardened contract).

Usage (from the repository root, network running):
    python scripts/v2_bench_faults.py --backend besu
    python scripts/v2_bench_faults.py --backend tester --n 20      # quick logic check, no network
Outputs: evidence/ledger/bench_faults_<backend>.json and a markdown summary.
"""
from __future__ import annotations
CALLKW = {}
RPC_URLS = {}
def rpc_url_for(w):
    return w.provider.endpoint_uri
from web3.exceptions import ContractLogicError
import argparse, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

from eth_abi import encode as abi_encode
from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3

HERE = Path(__file__).resolve().parent
POC = HERE.parent
ART = json.loads((HERE / "contracts_artifact.json").read_text())

MODEL_FILES = {  # hashed to produce real model identifiers when the files are present
    # The reported V2 runs hashed an earlier detector file that is not in this release,
    # so model_hash_stage_b from a rerun will differ from the evidence files.
    "stage_a": POC / "models" / "xgboost_tuned.joblib",
    "stage_b": POC / "models" / "best_v2.pt",
}
SIGNER_SEEDS = [b"ibs-signer-manufacturer-qc", b"ibs-signer-recycler-qc", b"ibs-signer-regulator-qc"]
ATTACKER_SEED = b"ibs-attacker-unregistered"


def k32(x: bytes) -> bytes:
    return Web3.keccak(x)


def file_model_hash(path: Path, label: str) -> bytes:
    if path.is_file():
        h = hashlib.sha256(path.read_bytes()).digest()
        return k32(label.encode() + h), True
    return k32(f"{label}:placeholder-model-id".encode()), False


class Chain:
    def __init__(self, backend: str, rpc: str, regulator_rpc: str | None):
        self.backend = backend
        if backend == "tester":
            from web3 import EthereumTesterProvider
            self.w3 = Web3(EthereumTesterProvider())
            accts = self.w3.eth.accounts
            # eth-tester ships funded, unlocked keys; use the known test keys
            from eth_tester import EthereumTester  # noqa
            keys = self.w3.provider.ethereum_tester.backend.account_keys
            self.deployer = Account.from_key(keys[0].to_bytes())
            self.attacker = Account.from_key(keys[1].to_bytes())
            self.w3_read = self.w3
            self.gas_price = None
        else:
            from web3.middleware import ExtraDataToPOAMiddleware
            def connect(url):
                w = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 120}))
                w.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
                if not w.is_connected():
                    sys.exit(f"ERROR: cannot connect to {url}. Is the Besu network running?")
                return w
            self.w3 = connect(rpc)
            self.w3_read = connect(regulator_rpc) if regulator_rpc else self.w3
            def load(p):
                k = (POC / "network" / "nodes" / p / "key").read_text().strip()
                return Account.from_key(k if k.startswith("0x") else "0x" + k)
            self.deployer = load("manufacturer")
            self.attacker = load("regulator")
            self.gas_price = 0
        self.chain_id = self.w3.eth.chain_id
        self.nonce = {}

    def next_nonce(self, acct):
        if acct.address not in self.nonce:
            self.nonce[acct.address] = self.w3.eth.get_transaction_count(acct.address, "pending")
        n = self.nonce[acct.address]; self.nonce[acct.address] += 1
        return n

    def build(self, fn, acct, gas=None):
        tx = {"from": acct.address, "nonce": self.next_nonce(acct), "chainId": self.chain_id}
        if self.gas_price is not None:
            tx["gasPrice"] = self.gas_price
        tx["gas"] = gas or int(fn.estimate_gas({"from": acct.address}) * 1.2) + 50_000
        return acct.sign_transaction(fn.build_transaction(tx)).raw_transaction

    def send(self, fn, acct, gas=None):
        raw = self.build(fn, acct, gas)
        t0 = time.perf_counter()
        h = self.w3.eth.send_raw_transaction(raw)
        r = self.w3.eth.wait_for_transaction_receipt(h, timeout=180, poll_latency=0.05)
        return r, (time.perf_counter() - t0) * 1000

    def deploy(self, name, *args):
        c = self.w3.eth.contract(abi=ART["contracts"][name]["abi"], bytecode=ART["contracts"][name]["bytecode"])
        r, ms = self.send(c.constructor(*args), self.deployer, gas=6_000_000)
        assert r.status == 1, f"deploy {name} failed"
        return self.w3.eth.contract(address=r.contractAddress, abi=ART["contracts"][name]["abi"]), r.gasUsed

    def now(self):
        return self.w3.eth.get_block("latest").timestamp


def summarize(ms, gas=None):
    ms = sorted(ms)
    d = {"n": len(ms), "mean_ms": round(statistics.mean(ms), 2), "sd_ms": round(statistics.stdev(ms), 2) if len(ms) > 1 else 0,
         "median_ms": round(statistics.median(ms), 2), "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2),
         "min_ms": round(ms[0], 2), "max_ms": round(ms[-1], 2)}
    if gas:
        d["gas_mean"] = round(statistics.mean(gas), 1); d["gas_min"] = min(gas); d["gas_max"] = max(gas)
    return d


class V2Signer:
    def __init__(self, ch: Chain, v2):
        self.ch, self.v2 = ch, v2
        self.signers = sorted([Account.from_key(k32(s)) for s in SIGNER_SEEDS], key=lambda a: int(a.address, 16))
        self.attacker_signer = Account.from_key(k32(ATTACKER_SEED))
        self.nonce = int(time.time() * 1000)

    def digest(self, channel, cid, payload_hash, mh, obs, nonce):
        return k32(abi_encode(["address", "uint256", "uint8", "bytes32", "bytes32", "bytes32", "uint256", "uint256"],
                              [self.v2.address, self.ch.chain_id, channel, k32(cid.encode()), payload_hash, mh, obs, nonce]))

    def att(self, channel, cid, payload_hash, mh, obs=None, nonce=None, signers=None):
        obs = self.ch.now() if obs is None else obs
        if nonce is None:
            self.nonce += 1; nonce = self.nonce
        d = self.digest(channel, cid, payload_hash, mh, obs, nonce)
        signers = self.signers[:2] if signers is None else signers
        signers = sorted(signers, key=lambda a: int(a.address, 16))
        sigs = [Account.sign_message(encode_defunct(primitive=d), s.key).signature for s in signers]
        return abi_encode(["bytes32", "uint256", "uint256", "bytes[]"], [mh, obs, nonce, sigs])


def ph_bool_uint(b, u):
    return k32(abi_encode(["bool", "uint256"], [b, u]))


def ph_disp(dec, reason):
    return k32(abi_encode(["bytes32", "bytes32"], [k32(dec.encode()), k32(reason.encode())]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["besu", "tester"], default="besu")
    ap.add_argument("--rpc", default=os.environ.get("MANUFACTURER_RPC", "http://127.0.0.1:8545"))
    ap.add_argument("--regulator-rpc", default="http://127.0.0.1:8547")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--burst", type=int, default=200)
    ap.add_argument("--max-age", type=int, default=3600)
    ap.add_argument("--out", default=None, help="output JSON path (default evidence/ledger/bench_faults_<backend>.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    # refuse to replace a shipped evidence file unless --force is given
    p = Path(a.out) if a.out else POC / "evidence" / "ledger" / f"bench_faults_{a.backend}.json"
    if not p.is_absolute():
        p = POC / p
    if p.exists() and not a.force:
        sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new path)")

    ch = Chain(a.backend, a.rpc, a.regulator_rpc if a.backend == "besu" else None)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "backend": a.backend, "chain_id": ch.chain_id,
           "compiler": ART["compiler"], "evm_version": ART["evmVersion"], "n_per_operation": a.n,
           "deployed_size_bytes": {k: v["deployed_size_bytes"] for k, v in ART["contracts"].items()}}
    print(f"backend={a.backend} chain_id={ch.chain_id} deployer={ch.deployer.address}")
    global CALLKW
    CALLKW = {"from": ch.deployer.address, "gas": 5_000_000} if a.backend == "besu" else {"from": ch.deployer.address}

    # ---------------- deploy fresh instances ----------------
    reg, g0 = ch.deploy("ComponentRegistry")
    v1, g1 = ch.deploy("GovernanceEngine", reg.address)
    c1, g2 = ch.deploy("ComplianceCertificate", v1.address)
    v2, g3 = ch.deploy("GovernanceEngineV2", reg.address, a.max_age)
    c2, g4 = ch.deploy("ComplianceCertificate", v2.address)
    out["deployment_gas"] = {"ComponentRegistry": g0, "GovernanceEngine_V1": g1, "ComplianceCertificate": g2,
                             "GovernanceEngineV2": g3}
    out["addresses"] = {"registry": reg.address, "v1": v1.address, "v2": v2.address, "cert_v1": c1.address, "cert_v2": c2.address}
    for fn in [v1.functions.setOracle(ch.deployer.address), v2.functions.setOracle(ch.deployer.address)]:
        assert ch.send(fn, ch.deployer)[0].status == 1
    S = V2Signer(ch, v2)
    for s in S.signers:
        assert ch.send(v2.functions.setSigner(s.address, True), ch.deployer)[0].status == 1
    assert ch.send(v2.functions.setThreshold(2), ch.deployer)[0].status == 1
    mhA, realA = file_model_hash(MODEL_FILES["stage_a"], "stage_a")
    mhB, realB = file_model_hash(MODEL_FILES["stage_b"], "stage_b")
    mhC = k32(b"stage_c:stage_c_disposition.py")
    for mh in (mhA, mhB, mhC):
        assert ch.send(v2.functions.setModelApproval(mh, True), ch.deployer)[0].status == 1
    out["v2_config"] = {"signers": [s.address for s in S.signers], "threshold": 2, "max_age_s": a.max_age,
                        "model_hash_stage_a": "0x" + mhA.hex(), "stage_a_hash_from_real_file": realA,
                        "model_hash_stage_b": "0x" + mhB.hex(), "stage_b_hash_from_real_file": realB}
    # off-chain digest must match the contract's
    obs = ch.now()
    assert v2.functions.submissionDigest(1, k32(b"X"), ph_bool_uint(True, 1), mhA, obs, 7).call() == \
        S.digest(1, "X", ph_bool_uint(True, 1), mhA, obs, 7), "digest mismatch"

    # ---------------- benchmark: writes ----------------
    N = a.n; tag = f"B{int(time.time())}"
    bench = {}
    def run(label, make_fn, acct=ch.deployer, sign_ms=None):
        ms, gas = [], []
        for i in range(N):
            r, t = ch.send(make_fn(i), acct)
            assert r.status == 1, f"{label} reverted at i={i}"
            ms.append(t); gas.append(r.gasUsed)
        bench[label] = summarize(ms, gas)
        print(f"  {label:32s} median {bench[label]['median_ms']:8.1f} ms  p95 {bench[label]['p95_ms']:8.1f}  gas {bench[label]['gas_mean']}")

    print("Benchmark (writes)")
    run("registry.registerComponent", lambda i: reg.functions.registerComponent(
        f"{tag}-{i}", "Factory-KL-01", "Reinforced Concrete", "wall_panel", f"L{i%40}-S{i%12}", "manufactured", ch.deployer.address))
    run("v1.submitHotspotForecast", lambda i: v1.functions.submitHotspotForecast(f"{tag}-{i}", True, 95))
    run("v1.submitContaminationVerdict", lambda i: v1.functions.submitContaminationVerdict(f"{tag}-{i}", True, 48))
    run("v1.submitDisposition", lambda i: v1.functions.submitDisposition(f"{tag}-{i}", "REUSE", "Condition 0.82; provenance favourable"))
    run("v1_cert.issueCertificate", lambda i: c1.functions.issueCertificate(f"{tag}-{i}"))
    sign_times = []
    def v2fn(kind):
        def f(i):
            t0 = time.perf_counter()
            if kind == "h":
                att = S.att(1, f"{tag}-{i}", ph_bool_uint(True, 95), mhA); fn = v2.functions.submitHotspotForecast(f"{tag}-{i}", True, 95, att)
            elif kind == "c":
                att = S.att(2, f"{tag}-{i}", ph_bool_uint(True, 48), mhB); fn = v2.functions.submitContaminationVerdict(f"{tag}-{i}", True, 48, att)
            else:
                dec, rs = "REUSE", "Condition 0.82; provenance favourable"
                att = S.att(3, f"{tag}-{i}", ph_disp(dec, rs), mhC); fn = v2.functions.submitDisposition(f"{tag}-{i}", dec, rs, att)
            sign_times.append((time.perf_counter() - t0) * 1000)
            return fn
        return f
    run("v2.submitHotspotForecast", v2fn("h"))
    run("v2.submitContaminationVerdict", v2fn("c"))
    run("v2.submitDisposition", v2fn("d"))
    run("v2_cert.issueCertificate", lambda i: c2.functions.issueCertificate(f"{tag}-{i}"))
    bench["v2_offchain_attestation_build_ms"] = summarize(sign_times)
    for ch_name in ["submitHotspotForecast", "submitContaminationVerdict", "submitDisposition"]:
        bench[f"overhead_{ch_name}"] = {
            "gas_increase": round(bench[f"v2.{ch_name}"]["gas_mean"] - bench[f"v1.{ch_name}"]["gas_mean"], 1),
            "gas_ratio": round(bench[f"v2.{ch_name}"]["gas_mean"] / bench[f"v1.{ch_name}"]["gas_mean"], 3),
            "median_latency_increase_ms": round(bench[f"v2.{ch_name}"]["median_ms"] - bench[f"v1.{ch_name}"]["median_ms"], 1)}

    # ---------------- benchmark: reads ----------------
    print("Benchmark (reads)")
    for label, w in [("registry.getComponent@manufacturer", ch.w3), ("registry.getComponent@regulator", ch.w3_read)]:
        if a.backend == "tester" and label.endswith("regulator"):
            continue
        rc = w.eth.contract(address=reg.address, abi=reg.abi); ms = []
        try:
            for i in range(N * 10):
                t0 = time.perf_counter(); rec = rc.functions.getComponent(f"{tag}-{i % N}").call(CALLKW, block_identifier="latest"); ms.append((time.perf_counter() - t0) * 1000)
                assert rec[0] == f"{tag}-{i % N}"
            bench[label] = summarize(ms); print(f"  {label:32s} median {bench[label]['median_ms']:.2f} ms  p95 {bench[label]['p95_ms']:.2f}")
        except Exception as e:
            # fall back to the raw JSON-RPC eth_call (same node round trip; result checked for the id instead of decoded)
            import requests
            url = rpc_url_for(w); ms = []; bad = 0; first = None
            for i in range(N * 10):
                cid = f"{tag}-{i % N}"
                data = rc.encode_abi("getComponent", args=[cid]) if hasattr(rc, "encode_abi") else rc.encodeABI("getComponent", args=[cid])
                t0 = time.perf_counter()
                rr = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "eth_call", "params": [{"to": reg.address, "data": data}, "latest"]}, timeout=60).json()
                ms.append((time.perf_counter() - t0) * 1000)
                if "result" not in rr or cid.encode().hex() not in rr["result"]:
                    bad += 1; first = first or (cid, str(rr)[:160])
            bench[label] = summarize(ms); bench[label]["method"] = "raw eth_call (undecoded)"; bench[label]["failed_calls"] = bad
            print(f"  {label:32s} median {bench[label]['median_ms']:.2f} ms  p95 {bench[label]['p95_ms']:.2f}  (raw eth_call; failed {bad}/{len(ms)}; web3 error: {str(e)[:60]})")
            if first: print("    first failing call:", first)
    # full audit-trail query: identity + disposition + rejection + certificate in one round
    ms = []; audit_retries = [0]
    try:
      for i in range(N):
        t0 = time.perf_counter()
        for _f in (reg.functions.getComponent(f"{tag}-{i}"), v2.functions.getDisposition(f"{tag}-{i}"),
                   v2.functions.isRejected(f"{tag}-{i}"), v2.functions.getDispositionProvenance(f"{tag}-{i}")):
            for _try in range(4):   # Besu returns a sporadic 'Internal error' (about 0.5% of eth_calls); retry, count it
                try: _f.call(CALLKW); break
                except Exception as _e:
                    audit_retries[0] += 1
                    if _try == 3: raise
        ms.append((time.perf_counter() - t0) * 1000)
      bench["audit_trail_query_4_calls"] = summarize(ms); bench["audit_trail_query_4_calls"]["eth_call_retries"] = audit_retries[0]
      print(f"  audit trail (4 calls)            median {bench['audit_trail_query_4_calls']['median_ms']:.2f} ms  (retries {audit_retries[0]})")
    except Exception as e:
      bench["audit_trail_query_4_calls"] = {"error": str(e)[:200]}; print("  audit trail query FAILED:", str(e)[:150])
    out["benchmark"] = bench

    # ---------------- burst throughput ----------------
    print("Burst throughput")
    thr = {}
    for ver in ["v1", "v2"]:
        raws = []
        for i in range(a.burst):
            cid = f"{tag}-T{ver}-{i}"
            if ver == "v1":
                fn = v1.functions.submitDisposition(cid, "RECYCLE", "burst")
            else:
                fn = v2.functions.submitDisposition(cid, "RECYCLE", "burst", S.att(3, cid, ph_disp("RECYCLE", "burst"), mhC))
            raws.append(ch.build(fn, ch.deployer, gas=400_000 if ver == "v1" else 600_000))
        b0 = ch.w3.eth.block_number
        node_n = ch.w3.eth.get_transaction_count(ch.deployer.address, "pending")
        print(f"  [{ver}] first burst nonce {ch.nonce.get(ch.deployer.address, 0) - len(raws)} | node pending nonce {node_n} | txs {len(raws)}")
        t0 = time.perf_counter(); hashes = []; rs = []; waited = 0; windows = 0
        for idx, raw in enumerate(raws):
            for attempt_no in range(3):
                try:
                    hashes.append(ch.w3.eth.send_raw_transaction(raw)); break
                except Exception as e:
                    if "too distant" in str(e) and len(hashes) > waited:
                        # the node accepts only a window of queued txs per sender: wait for those to confirm, then continue
                        rs += [ch.w3.eth.wait_for_transaction_receipt(h, timeout=600, poll_latency=0.1) for h in hashes[waited:]]
                        waited = len(hashes); windows += 1
                    else:
                        print(f"  [{ver}] send failed at tx {idx}/{len(raws)}: {str(e)[:120]}"); raise
        rs += [ch.w3.eth.wait_for_transaction_receipt(h, timeout=600, poll_latency=0.1) for h in hashes[waited:]]
        dt = time.perf_counter() - t0
        if windows: print(f"  [{ver}] node queue window reached {windows} time(s); sent in windows")
        blocks = sorted({r.blockNumber for r in rs})
        thr[ver] = {"n_tx": a.burst, "all_success": all(r.status == 1 for r in rs), "wall_s": round(dt, 2),
                    "tx_per_s": round(a.burst / dt, 2), "blocks_used": len(blocks),
                    "send_windows": windows, "max_tx_in_one_block": max(sum(1 for r in rs if r.blockNumber == b) for b in blocks)}
        print(f"  {ver}: {thr[ver]}")
    out["burst_throughput"] = thr

    # ---------------- fault injection ----------------
    print("Fault injection")
    faults = []
    def attempt(fn, acct=ch.deployer):
        """Return (accepted, reason). Uses eth_call for the revert reason, then a real tx for evidence."""
        reason = None
        try:
            fn.call({"from": acct.address, "gas": 800_000})
        except ContractLogicError as e:  # genuine revert with reason
            reason = str(e)[:160]
        except Exception as e:  # node/RPC problem, not a revert: decide by the real transaction below
            print("    (eth_call unavailable, using on-chain receipt:", str(e)[:60], ")")
        if reason is not None:
            return False, reason
        r, _ = ch.send(fn, acct, gas=800_000)
        return r.status == 1, None if r.status == 1 else "reverted on-chain"
    def record(mode, case, ver, expect_accept, accepted, reason):
        ok = (accepted == expect_accept)
        faults.append({"failure_mode": mode, "case": case, "contract": ver, "accepted": accepted,
                       "revert_reason": reason, "attack_blocked": (not accepted) if mode != "positive_control" else None,
                       "expected_accepted": expect_accept, "outcome_as_expected": ok})
        print(f"  [{ver}] {mode:28s} {case:52s} accepted={accepted} {('(' + reason.split(':')[-1].strip() + ')') if reason else ''}")

    cid = f"{tag}-FAULT"; dec, rs = "REUSE", "fault-test"
    # positive controls
    record("positive_control", "valid V1 oracle submission", "V1", True, *attempt(v1.functions.submitDisposition(cid, dec, rs)))
    good = S.att(3, cid, ph_disp(dec, rs), mhC)
    record("positive_control", "valid V2 submission, 2-of-3 signatures", "V2", True, *attempt(v2.functions.submitDisposition(cid, dec, rs, good)))
    # 1. compromised key
    record("1_compromised_oracle", "holder of oracle key submits forged verdict", "V1", True,
           *attempt(v1.functions.submitDisposition(cid + "-F", "DISPOSE", "forged")))
    one = S.att(3, cid + "-F", ph_disp("DISPOSE", "forged"), mhC, signers=[S.signers[0]])
    record("1_compromised_oracle", "relayer key + ONE stolen signer key (1 of 2 needed)", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-F", "DISPOSE", "forged", one)))
    fake = S.att(3, cid + "-F", ph_disp("DISPOSE", "forged"), mhC, signers=[S.attacker_signer, S.signers[0]])
    record("1_compromised_oracle", "relayer key + attacker-made signature", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-F", "DISPOSE", "forged", fake)))
    # 2. replay
    record("2_replay", "identical resubmission of a valid message", "V1", True,
           *attempt(v1.functions.submitDisposition(cid, dec, rs)))
    record("2_replay", "identical resubmission of a valid message", "V2", False,
           *attempt(v2.functions.submitDisposition(cid, dec, rs, good)))
    # 3. stale input
    record("3_stale_input", "observation 2 h old (V1 has no observation-time field)", "V1", True,
           *attempt(v1.functions.submitDisposition(cid + "-S", dec, rs)))
    stale = S.att(3, cid + "-S", ph_disp(dec, rs), mhC, obs=ch.now() - 7200)
    record("3_stale_input", "observation 2 h old (max age 1 h)", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-S", dec, rs, stale)))
    fut = S.att(3, cid + "-S2", ph_disp(dec, rs), mhC, obs=ch.now() + 3600)
    record("3_stale_input", "observation dated 1 h in the future", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-S2", dec, rs, fut)))
    # 4. unversioned / unapproved model
    record("4_unversioned_model", "output from an unregistered model (V1 has no model field)", "V1", True,
           *attempt(v1.functions.submitDisposition(cid + "-M", dec, rs)))
    rogue = S.att(3, cid + "-M", ph_disp(dec, rs), k32(b"stage_c:unapproved-v0"))
    record("4_unversioned_model", "output from an unregistered model hash", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-M", dec, rs, rogue)))
    mh_old = k32(b"stage_a:retired-model")
    assert ch.send(v2.functions.setModelApproval(mh_old, True), ch.deployer)[0].status == 1
    assert ch.send(v2.functions.setModelApproval(mh_old, False), ch.deployer)[0].status == 1
    revoked = S.att(1, cid + "-M2", ph_bool_uint(True, 90), mh_old)
    record("4_unversioned_model", "output from a model whose approval was revoked", "V2", False,
           *attempt(v2.functions.submitHotspotForecast(cid + "-M2", True, 90, revoked)))
    # extra checks
    tam = S.att(3, cid + "-P", ph_disp("REUSE", "orig"), mhC)
    record("extra_payload_tampering", "valid signatures over REUSE, submitted as DISPOSE", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-P", "DISPOSE", "orig", tam)))
    dup = S.att(3, cid + "-D", ph_disp(dec, rs), mhC, signers=[S.signers[0]])
    dup_dec = list(__import__("eth_abi").decode(["bytes32", "uint256", "uint256", "bytes[]"], dup))
    dup_dec[3] = [dup_dec[3][0], dup_dec[3][0]]
    record("extra_duplicate_signer", "same signer's signature counted twice", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-D", dec, rs, abi_encode(["bytes32", "uint256", "uint256", "bytes[]"], dup_dec))))
    record("extra_non_oracle_sender", "non-oracle account submits", "V1", False,
           *attempt(v1.functions.submitDisposition(cid + "-N", dec, rs), acct=ch.attacker))
    record("extra_non_oracle_sender", "non-oracle account submits valid attestation", "V2", False,
           *attempt(v2.functions.submitDisposition(cid + "-N", dec, rs, S.att(3, cid + "-N", ph_disp(dec, rs), mhC)), acct=ch.attacker))
    # stored provenance check
    prov = v2.functions.getDispositionProvenance(cid).call()
    out["fault_injection"] = faults
    out["fault_summary"] = {
        "v1_attacks_blocked": f"{sum(1 for f in faults if f['contract']=='V1' and f['failure_mode']!='positive_control' and not f['accepted'])}"
                              f" of {sum(1 for f in faults if f['contract']=='V1' and f['failure_mode']!='positive_control')}",
        "v2_attacks_blocked": f"{sum(1 for f in faults if f['contract']=='V2' and f['failure_mode']!='positive_control' and not f['accepted'])}"
                              f" of {sum(1 for f in faults if f['contract']=='V2' and f['failure_mode']!='positive_control')}",
        "all_outcomes_as_expected": all(f["outcome_as_expected"] for f in faults),
        "v2_stored_model_hash_matches": prov[0] == mhC,
    }
    print(out["fault_summary"])

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print("saved", p)


if __name__ == "__main__":
    main()
