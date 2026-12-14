#!/usr/bin/env python3
"""
v3_bench_faults.py - benchmark and extended fault injection for GovernanceEngineV3 (Dec 2026 revision).

V3 = V2 checks + consortium administration (2-of-3 administrators, no owner key) + any registered
relayer may submit (one per organization) + input hash in the signed digest + observation time
taken from the data record.

Runs against
  --backend besu    the 4-node Besu QBFT network (manufacturer RPC http://127.0.0.1:8545)
  --backend tester  an in-memory EVM (eth-tester), logic and gas only

Usage (from the repository root, network running):
    node scripts/compile_v3.js                      # once: writes scripts/contracts_artifact_v3.json
    python scripts/v3_bench_faults.py --backend besu --n 30
Output: evidence/oracle/bench_faults_v3_<backend>.json
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

from eth_abi import encode as abi_encode, decode as abi_decode
from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3
from web3.exceptions import ContractLogicError

HERE = Path(__file__).resolve().parent
POC = HERE.parent
import os as _os
ART = json.loads((HERE / _os.environ.get("V3_ARTIFACT", "contracts_artifact_v3.json")).read_text())  # V3_ARTIFACT=contracts_artifact_v3os.json for the one-shot contract
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SIGNER_SEEDS = [b"ibs-signer-manufacturer-qc", b"ibs-signer-recycler-qc", b"ibs-signer-regulator-qc"]
ATTACKER_SEED = b"ibs-attacker-unregistered"
ATT_TYPES = ["bytes32", "bytes32", "uint256", "uint256", "bytes[]"]


def k32(x: bytes) -> bytes:
    return Web3.keccak(x)


class Chain:
    def __init__(self, backend, rpc, read_rpc=None):
        self.backend = backend
        if backend == "tester":
            from web3 import EthereumTesterProvider
            self.w3 = Web3(EthereumTesterProvider())
            keys = self.w3.provider.ethereum_tester.backend.account_keys
            accts = [Account.from_key(k.to_bytes()) for k in keys[:5]]
            self.orgs = {"manufacturer": accts[0], "recycler": accts[1], "regulator": accts[2]}
            self.attacker = accts[3]; self.gas_price = None
        else:
            from web3.middleware import ExtraDataToPOAMiddleware
            self.w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 120}))
            self.w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            if not self.w3.is_connected():
                sys.exit(f"ERROR: cannot connect to {rpc}. Is the Besu network running?")
            def load(p):
                k = (POC / "network" / "nodes" / p / "key").read_text().strip()
                return Account.from_key(k if k.startswith("0x") else "0x" + k)
            self.orgs = {p: load(p) for p in ("manufacturer", "recycler", "regulator")}
            self.attacker = load("bootnode") if (POC / "network" / "nodes" / "bootnode" / "key").exists() \
                else Account.from_key(k32(b"ibs-attacker-relayer"))
            self.gas_price = 0
        self.w3_read = self.w3
        if backend == "besu" and read_rpc:
            from web3.middleware import ExtraDataToPOAMiddleware
            self.w3_read = Web3(Web3.HTTPProvider(read_rpc, request_kwargs={"timeout": 120}))
            self.w3_read.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
        self.deployer = self.orgs["manufacturer"]
        self.chain_id = self.w3.eth.chain_id
        self.nonce = {}

    def next_nonce(self, acct):
        if acct.address not in self.nonce:
            self.nonce[acct.address] = self.w3.eth.get_transaction_count(acct.address, "pending")
        n = self.nonce[acct.address]; self.nonce[acct.address] += 1
        return n

    def send(self, fn, acct, gas=None):
        tx = {"from": acct.address, "nonce": self.next_nonce(acct), "chainId": self.chain_id,
              "gas": gas or int(fn.estimate_gas({"from": acct.address}) * 1.2) + 50_000}
        if self.gas_price is not None:
            tx["gasPrice"] = self.gas_price
        raw = acct.sign_transaction(fn.build_transaction(tx)).raw_transaction
        t0 = time.perf_counter()
        h = self.w3.eth.send_raw_transaction(raw)
        r = self.w3.eth.wait_for_transaction_receipt(h, timeout=180, poll_latency=0.05)
        return r, (time.perf_counter() - t0) * 1000

    def deploy(self, name, *args):
        c = self.w3.eth.contract(abi=ART["contracts"][name]["abi"], bytecode=ART["contracts"][name]["bytecode"])
        r, _ = self.send(c.constructor(*args), self.deployer, gas=8_000_000)
        assert r.status == 1, f"deploy {name} failed"
        return self.w3.eth.contract(address=r.contractAddress, abi=ART["contracts"][name]["abi"]), r.gasUsed

    def now(self):
        return self.w3.eth.get_block("latest").timestamp


def summarize(ms, gas=None):
    ms = sorted(ms)
    d = {"n": len(ms), "mean_ms": round(statistics.mean(ms), 2), "median_ms": round(statistics.median(ms), 2),
         "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2), "min_ms": round(ms[0], 2), "max_ms": round(ms[-1], 2)}
    if gas:
        d["gas_mean"] = round(statistics.mean(gas), 1)
        g = sorted(gas)
        d["gas_median"] = statistics.median(g); d["gas_p95"] = g[int(0.95 * (len(g) - 1))]
    return d


class Signers:
    def __init__(self, ch):
        self.ch = ch
        self.named = {n: Account.from_key(k32(sd)) for n, sd in zip(("manufacturer", "recycler", "regulator"), SIGNER_SEEDS)}
        self.signers = sorted(self.named.values(), key=lambda a: int(a.address, 16))
        self.extra = Account.from_key(k32(b"ibs-signer-contractor-qc"))
        self.attacker = Account.from_key(k32(ATTACKER_SEED))
        # operator of each channel: its signer key does not count on that channel (V3)
        self.op = {1: self.named["manufacturer"], 2: self.named["regulator"], 3: self.named["recycler"]}
        self.revoked = set()
        self.nonce = int(time.time() * 1000)

    def nonop(self, channel):
        return sorted([x for x in self.signers if x.address != self.op[channel].address and x.address not in self.revoked],
                      key=lambda a: int(a.address, 16))[:2]

    def digest(self, contract_addr, channel, cid, payload_hash, mh, ih, obs, nonce, chain_id=None):
        return k32(abi_encode(
            ["bytes32", "address", "uint256", "uint8", "bytes32", "bytes32", "bytes32", "bytes32", "uint256", "uint256"],
            [k32(b"IBS-GovernanceEngine-V3"), contract_addr, self.ch.chain_id if chain_id is None else chain_id,
             channel, k32(cid.encode()), payload_hash, mh, ih, obs, nonce]))

    def att(self, contract, channel, cid, payload_hash, mh, ih=None, obs=None, nonce=None, signers=None,
            chain_id=None, sort=True, raw_sigs=None):
        ih = k32(f"image:{cid}".encode()) if ih is None else ih
        obs = int(time.time()) if obs is None else obs     # observation time = capture time of the record
        if nonce is None:
            self.nonce += 1; nonce = self.nonce
        d = self.digest(contract.address, channel, cid, payload_hash, mh, ih, obs, nonce, chain_id)
        signers = self.nonop(channel) if signers is None else signers
        if sort:
            signers = sorted(signers, key=lambda a: int(a.address, 16))
        sigs = raw_sigs if raw_sigs is not None else \
            [Account.sign_message(encode_defunct(primitive=d), s.key).signature for s in signers]
        return abi_encode(ATT_TYPES, [mh, ih, obs, nonce, sigs])


def high_s(sig: bytes) -> bytes:
    r, s, v = sig[:32], int.from_bytes(sig[32:64], "big"), sig[64]
    s2 = SECP_N - s
    v2 = 27 if v == 28 else 28
    return r + s2.to_bytes(32, "big") + bytes([v2])


def ph_bool_uint(b, u):
    return k32(abi_encode(["bool", "uint256"], [b, u]))


def ph_disp(dec, reason):
    return k32(abi_encode(["bytes32", "bytes32"], [k32(dec.encode()), k32(reason.encode())]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["besu", "tester"], default="besu")
    ap.add_argument("--rpc", default=os.environ.get("MANUFACTURER_RPC", "http://127.0.0.1:8545"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-age", type=int, default=3600)
    ap.add_argument("--out", default=None, help="output JSON path (default evidence/oracle/bench_faults_v3_<backend>.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    # refuse to replace a shipped evidence file unless --force is given
    p = Path(a.out) if a.out else POC / "evidence" / "oracle" / f"bench_faults_v3_{a.backend}.json"
    if not p.is_absolute():
        p = POC / p
    if p.exists() and not a.force:
        sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new path)")
    ch = Chain(a.backend, a.rpc)
    M, R, G = ch.orgs["manufacturer"], ch.orgs["recycler"], ch.orgs["regulator"]
    S = Signers(ch)
    mhA, mhB, mhC = k32(b"stage_a:xgboost_tuned"), k32(b"stage_b:best_v2.pt"), k32(b"stage_c:stage_c_disposition_v3.py")
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "backend": a.backend, "chain_id": ch.chain_id,
           "compiler": ART["compiler"], "n_per_operation": a.n,
           "deployed_size_bytes": {k: v["deployed_size_bytes"] for k, v in ART["contracts"].items()}}
    print(f"backend={a.backend} chain_id={ch.chain_id}")

    reg, g0 = ch.deploy("ComponentRegistry")
    admins = [M.address, R.address, G.address]
    v3args = (reg.address, a.max_age, admins, 2, [s.address for s in S.signers], 2,
              [M.address, R.address, G.address], [mhA, mhB, mhC], [S.op[c].address for c in (1, 2, 3)])
    v3, g1 = ch.deploy("GovernanceEngineV3", *v3args)
    v3b, _ = ch.deploy("GovernanceEngineV3", *v3args)          # second instance, for cross-contract replay
    cert, _ = ch.deploy("ComplianceCertificate", v3.address)
    v2, g2 = ch.deploy("GovernanceEngineV2", reg.address, a.max_age)   # V2 for a same-run gas comparison
    assert ch.send(v2.functions.setOracle(M.address), M)[0].status == 1
    for s in S.signers:
        assert ch.send(v2.functions.setSigner(s.address, True), M)[0].status == 1
    assert ch.send(v2.functions.setThreshold(2), M)[0].status == 1
    for mh in (mhA, mhB, mhC):
        assert ch.send(v2.functions.setModelApproval(mh, True), M)[0].status == 1
    out["deployment_gas"] = {"GovernanceEngineV3": g1, "GovernanceEngineV2": g2}
    out["v3_config"] = {"admins": admins, "admin_threshold": 2, "signers": [s.address for s in S.signers],
                        "channel_operator_signers": {c: S.op[c].address for c in (1, 2, 3)},
                        "threshold": 2, "relayers": admins, "max_age_s": a.max_age}
    obs = int(time.time())
    assert v3.functions.submissionDigest(1, k32(b"X"), ph_bool_uint(True, 1), mhA, k32(b"img"), obs, 7).call() == \
        S.digest(v3.address, 1, "X", ph_bool_uint(True, 1), mhA, k32(b"img"), obs, 7), "digest mismatch"

    # ---------------- benchmark ----------------
    N = a.n; tag = f"V3B{int(time.time())}"; bench = {}
    def run(label, make_fn, acct):
        ms, gas = [], []
        for i in range(N):
            r, t = ch.send(make_fn(i), acct); assert r.status == 1, f"{label} reverted at {i}"
            ms.append(t); gas.append(r.gasUsed)
        bench[label] = summarize(ms, gas)
        print(f"  {label:34s} median {bench[label]['median_ms']:8.1f} ms  p95 {bench[label]['p95_ms']:8.1f}  gas {bench[label]['gas_mean']}")
    def v2att(channel, cid, ph, mh):
        S.nonce += 1; o = ch.now()
        d = k32(abi_encode(["address", "uint256", "uint8", "bytes32", "bytes32", "bytes32", "uint256", "uint256"],
                           [v2.address, ch.chain_id, channel, k32(cid.encode()), ph, mh, o, S.nonce]))
        sigs = [Account.sign_message(encode_defunct(primitive=d), s.key).signature for s in S.signers[:2]]
        return abi_encode(["bytes32", "uint256", "uint256", "bytes[]"], [mh, o, S.nonce, sigs])
    print("Benchmark (writes)")
    dec, rs = "REUSE", "Condition 0.82; provenance favourable"
    run("v2.submitHotspotForecast", lambda i: v2.functions.submitHotspotForecast(f"{tag}-2h{i}", True, 95, v2att(1, f"{tag}-2h{i}", ph_bool_uint(True, 95), mhA)), M)
    run("v2.submitContaminationVerdict", lambda i: v2.functions.submitContaminationVerdict(f"{tag}-2c{i}", True, 48, v2att(2, f"{tag}-2c{i}", ph_bool_uint(True, 48), mhB)), M)
    run("v2.submitDisposition", lambda i: v2.functions.submitDisposition(f"{tag}-2d{i}", dec, rs, v2att(3, f"{tag}-2d{i}", ph_disp(dec, rs), mhC)), M)
    relayers = [M, R, G]
    for label, fn in [
        ("v3.submitHotspotForecast", lambda i: v3.functions.submitHotspotForecast(f"{tag}-h{i}", True, 95, S.att(v3, 1, f"{tag}-h{i}", ph_bool_uint(True, 95), mhA))),
        ("v3.submitContaminationVerdict", lambda i: v3.functions.submitContaminationVerdict(f"{tag}-c{i}", True, 48, S.att(v3, 2, f"{tag}-c{i}", ph_bool_uint(True, 48), mhB))),
        ("v3.submitDisposition", lambda i: v3.functions.submitDisposition(f"{tag}-d{i}", dec, rs, S.att(v3, 3, f"{tag}-d{i}", ph_disp(dec, rs), mhC)))]:
        ms, gas = [], []
        for i in range(N):   # rotate relayers across the three organizations
            r, t = ch.send(fn(i), relayers[i % 3]); assert r.status == 1, f"{label} reverted at {i}"
            ms.append(t); gas.append(r.gasUsed)
        bench[label] = summarize(ms, gas)
        print(f"  {label:34s} median {bench[label]['median_ms']:8.1f} ms  p95 {bench[label]['p95_ms']:8.1f}  gas {bench[label]['gas_mean']}")
    run("v3_cert.issueCertificate", lambda i: cert.functions.issueCertificate(f"{tag}-d{i}"), M)
    for c in ("submitHotspotForecast", "submitContaminationVerdict", "submitDisposition"):
        bench[f"v3_minus_v2_gas_{c}"] = round(bench[f"v3.{c}"]["gas_mean"] - bench[f"v2.{c}"]["gas_mean"], 1)
    # administration cost: one approval (pending) + one approval that executes
    salt = int(time.time())
    data = v3.encode_abi("setModelApproval", args=[k32(b"stage_c:bench-model"), True]) if hasattr(v3, "encode_abi") \
        else v3.encodeABI(fn_name="setModelApproval", args=[k32(b"stage_c:bench-model"), True])
    r1, t1 = ch.send(v3.functions.approveAdminCall(data, salt), M)
    r2, t2 = ch.send(v3.functions.approveAdminCall(data, salt), R)
    bench["v3_admin_change_2_of_3"] = {"gas_first_approval": r1.gasUsed, "gas_executing_approval": r2.gasUsed,
                                       "latency_ms": [round(t1, 1), round(t2, 1)],
                                       "executed": v3.functions.approvedModel(k32(b"stage_c:bench-model")).call()}
    print("  admin change:", bench["v3_admin_change_2_of_3"])
    out["benchmark"] = bench

    # ---------------- fault injection ----------------
    print("Fault injection (V3)")
    faults = []
    def attempt(fn, acct):
        try:
            fn.call({"from": acct.address, "gas": 1_500_000})
        except ContractLogicError as e:
            return False, str(e)[:160]
        except Exception as e:
            if "revert" in str(e).lower():
                return False, str(e)[:160]
            print("    (eth_call unavailable:", str(e)[:60], ")")
        r, _ = ch.send(fn, acct, gas=1_500_000)
        return r.status == 1, None if r.status == 1 else "reverted on-chain"
    def record(group, case, expect, res):
        acc, reason = res
        faults.append({"group": group, "case": case, "accepted": acc, "revert_reason": reason,
                       "expected_accepted": expect, "outcome_as_expected": acc == expect})
        tail = ("(" + reason.split(":")[-1].strip() + ")") if reason else ""
        print(f"  {'OK ' if acc == expect else 'BAD'} {group:24s} {case:62s} accepted={acc} {tail}")
    cid = f"{tag}-F"
    D = lambda c, d=dec, r=rs: ph_disp(d, r)
    sub = lambda c, att, d=dec, r=rs, contract=v3: contract.functions.submitDisposition(c, d, r, att)

    # positive controls and relayer censorship
    good = S.att(v3, 3, cid, D(cid), mhC)
    record("positive_control", "valid submission, 2-of-3 signatures, manufacturer relayer", True, attempt(sub(cid, good), M))
    g2 = S.att(v3, 3, cid + "-cens", D(cid), mhC)
    record("relayer_censorship", "manufacturer relayer withholds; recycler relayer submits the same attestation", True,
           attempt(sub(cid + "-cens", g2), R))
    soon = S.att(v3, 3, cid + "-skew", D(cid), mhC, obs=int(time.time()) + 30)
    record("positive_control", "observation 30 s ahead of block time (within 60 s skew)", True, attempt(sub(cid + "-skew", soon), M))
    # 1. compromised keys
    record("1_compromised_key", "relayer + ONE signer key (2 needed)", False,
           attempt(sub(cid + "-1", S.att(v3, 3, cid + "-1", D(cid), mhC, signers=[S.signers[0]])), M))
    record("1_compromised_key", "operator's own signer key + one other signer (operator key does not count)", False,
           attempt(sub(cid + "-op", S.att(v3, 3, cid + "-op", D(cid), mhC, signers=[S.op[3], S.nonop(3)[0]])), R))
    record("1_compromised_key", "relayer + attacker-made signature", False,
           attempt(sub(cid + "-1b", S.att(v3, 3, cid + "-1b", D(cid), mhC, signers=[S.attacker, S.signers[0]])), M))
    record("1_compromised_key", "unregistered account submits a valid attestation", False,
           attempt(sub(cid + "-1c", S.att(v3, 3, cid + "-1c", D(cid), mhC)), ch.attacker))
    # 2. replay
    record("2_replay", "identical resubmission", False, attempt(sub(cid, good), R))
    a_cross = S.att(v3, 3, cid + "-x", ph_bool_uint(True, 48), mhC)      # signed for the disposition channel
    record("2_replay", "cross-channel: disposition attestation submitted as contamination verdict", False,
           attempt(v3.functions.submitContaminationVerdict(cid + "-x", True, 48, a_cross), M))
    a_v3b = S.att(v3, 3, cid + "-y", D(cid), mhC)                          # signed for instance 1
    record("2_replay", "cross-contract: attestation for one instance sent to another", False,
           attempt(sub(cid + "-y", a_v3b, contract=v3b), M))
    a_chain = S.att(v3, 3, cid + "-z", D(cid), mhC, chain_id=ch.chain_id + 1)
    record("2_replay", "cross-chain: attestation signed for another chain id", False, attempt(sub(cid + "-z", a_chain), M))
    # 3. stale input
    record("3_stale_input", "observation 2 h old (max age 1 h)", False,
           attempt(sub(cid + "-s", S.att(v3, 3, cid + "-s", D(cid), mhC, obs=int(time.time()) - 7200)), M))
    record("3_stale_input", "observation 1 h in the future", False,
           attempt(sub(cid + "-s2", S.att(v3, 3, cid + "-s2", D(cid), mhC, obs=int(time.time()) + 3600)), M))
    # 4. model provenance
    record("4_model_provenance", "unapproved model hash", False,
           attempt(sub(cid + "-m", S.att(v3, 3, cid + "-m", D(cid), k32(b"stage_c:unapproved"))), M))
    # signature encoding
    base = S.att(v3, 3, cid + "-hs", D(cid), mhC)
    mh_, ih_, o_, n_, sigs_ = abi_decode(ATT_TYPES, base)
    record("signature_encoding", "high-s (malleated) signature", False,
           attempt(sub(cid + "-hs", abi_encode(ATT_TYPES, [mh_, ih_, o_, n_, [high_s(sigs_[0]), sigs_[1]]])), M))
    record("signature_encoding", "signer array not sorted", False,
           attempt(sub(cid + "-us", S.att(v3, 3, cid + "-us", D(cid), mhC, signers=list(reversed(S.nonop(3))), sort=False)), M))
    one = S.att(v3, 3, cid + "-dup", D(cid), mhC, signers=[S.nonop(3)[0]])
    mh_, ih_, o_, n_, sigs_ = abi_decode(ATT_TYPES, one)
    record("signature_encoding", "same signer's signature twice", False,
           attempt(sub(cid + "-dup", abi_encode(ATT_TYPES, [mh_, ih_, o_, n_, [sigs_[0], sigs_[0]]])), M))
    # input binding and payload tampering
    a_in = S.att(v3, 3, cid + "-in", D(cid), mhC, ih=k32(b"image-A"))
    mh_, ih_, o_, n_, sigs_ = abi_decode(ATT_TYPES, a_in)
    record("input_binding", "signatures over image A submitted with the hash of image B", False,
           attempt(sub(cid + "-in", abi_encode(ATT_TYPES, [mh_, k32(b"image-B"), o_, n_, sigs_])), M))
    a_tam = S.att(v3, 3, cid + "-p", ph_disp("REUSE", "orig"), mhC)
    record("payload_tampering", "signatures over REUSE submitted as DISPOSE", False,
           attempt(sub(cid + "-p", a_tam, d="DISPOSE", r="orig"), M))
    # administration (owner compromise)
    record("admin_compromise", "one administrator calls setSigner directly", False,
           attempt(v3.functions.setSigner(S.attacker.address, True), M))
    salt = int(time.time()) + 1
    add_att = v3.encode_abi("setSigner", args=[S.attacker.address, True]) if hasattr(v3, "encode_abi") \
        else v3.encodeABI(fn_name="setSigner", args=[S.attacker.address, True])
    r, _ = ch.send(v3.functions.approveAdminCall(add_att, salt), M)
    pending = not v3.functions.isSigner(S.attacker.address).call()
    record("admin_compromise", "one administrator approves adding an attacker signer: change pending", True, (r.status == 1 and pending, None))
    record("admin_compromise", "same administrator approves the same change again", False,
           attempt(v3.functions.approveAdminCall(add_att, salt), M))
    record("admin_compromise", "attacker signer + one real signer after the single approval", False,
           attempt(sub(cid + "-ad", S.att(v3, 3, cid + "-ad", D(cid), mhC, signers=[S.attacker, S.nonop(3)[0]])), M))
    record("admin_compromise", "non-administrator approves an administrative change", False,
           attempt(v3.functions.approveAdminCall(add_att, salt), ch.attacker))
    enc = (lambda fn, args: v3.encode_abi(fn, args=args)) if hasattr(v3, "encode_abi") else (lambda fn, args: v3.encodeABI(fn_name=fn, args=args))
    # a change that would leave no quorum once the operator's key is excluded (threshold 3 of 3 signers)
    th3 = enc("setThreshold", [3])
    ch.send(v3.functions.approveAdminCall(th3, salt + 12), M)
    record("admin_change", "change that would leave no quorum without the operator (threshold 3 of 3)", False,
           attempt(v3.functions.approveAdminCall(th3, salt + 12), R))
    # stale approval: one administrator approves P; another change executes; a second approval of P must not execute it
    stale = enc("setSigner", [S.attacker.address, True])
    ch.send(v3.functions.approveAdminCall(stale, salt + 10), M)
    addx = enc("setSigner", [S.extra.address, True])      # a fourth signer (contractor QC), executed by 2 of 3
    ch.send(v3.functions.approveAdminCall(addx, salt + 11), M); r, _ = ch.send(v3.functions.approveAdminCall(addx, salt + 11), R)
    record("admin_change", "2-of-3 administrators add a fourth signer: change executed", True,
           (r.status == 1 and v3.functions.isSigner(S.extra.address).call(), None))
    S.signers = sorted(S.signers + [S.extra], key=lambda x: int(x.address, 16))
    r, _ = ch.send(v3.functions.approveAdminCall(stale, salt + 10), G)
    record("admin_compromise", "approval given before another change executed, completed afterwards: not executed", True,
           (r.status == 1 and not v3.functions.isSigner(S.attacker.address).call(), None))
    nonce_before = v3.functions.configNonce().call()
    r, _ = ch.send(v3.functions.approveAdminCall(addx, salt + 11), M)
    record("admin_compromise", "one administrator re-approves an executed change: nothing re-executes", True,
           (r.status == 1 and v3.functions.configNonce().call() == nonce_before, None))
    # revocation between signing and submission
    victim = S.nonop(3)[1]
    pre = S.att(v3, 3, cid + "-rv", D(cid), mhC, signers=S.nonop(3))
    rv = enc("setSigner", [victim.address, False])
    ch.send(v3.functions.approveAdminCall(rv, salt + 1), M)
    r, _ = ch.send(v3.functions.approveAdminCall(rv, salt + 1), G)
    S.revoked.add(victim.address)
    record("admin_change", "2-of-3 administrators revoke a signer: change executed", True,
           (r.status == 1 and not v3.functions.isSigner(victim.address).call(), None))
    record("signer_revocation", "attestation signed before the signer was revoked", False, attempt(sub(cid + "-rv", pre), M))
    mr = v3.encode_abi("setModelApproval", args=[mhA, False]) if hasattr(v3, "encode_abi") \
        else v3.encodeABI(fn_name="setModelApproval", args=[mhA, False])
    ch.send(v3.functions.approveAdminCall(mr, salt + 2), R); ch.send(v3.functions.approveAdminCall(mr, salt + 2), G)
    record("4_model_provenance", "model whose approval was revoked by 2-of-3 administrators", False,
           attempt(v3.functions.submitHotspotForecast(cid + "-mr", True, 90,
                   S.att(v3, 1, cid + "-mr", ph_bool_uint(True, 90), mhA)), M))

    record("certificate", "certificate requested for a component with no recorded disposition", False,
           attempt(cert.functions.issueCertificate(cid + "-none"), M))
    # one-shot disposition: a second valid quorum (different signer set, different relayer) tries to overwrite
    # the disposition already recorded for cid (REUSE) with DISPOSE
    q2 = S.nonop(3)
    ow = S.att(v3, 3, cid, D(cid, "DISPOSE", "second quorum override"), mhC, signers=q2)
    res_ow = attempt(sub(cid, ow, d="DISPOSE", r="second quorum override"), R)
    record("disposition_overwrite", "second valid quorum submits a different disposition for a recorded component", False, res_ow)
    disp_after = v3.functions.getDisposition(cid).call()
    out["disposition_overwrite_check"] = {
        "second_quorum_signers": [x.address for x in q2], "second_quorum_relayer": R.address,
        "revert_reason_is_already_recorded": bool(res_ow[1]) and "disposition already recorded" in res_ow[1],
        "stored_decision_after": disp_after[0], "stored_reason_after": disp_after[1]}
    prov = v3.functions.getDispositionProvenance(cid).call()
    out["fault_injection"] = faults
    neg = [f for f in faults if not f["expected_accepted"]]
    out["fault_summary"] = {
        "negative_cases": len(neg), "negative_rejected": sum(1 for f in neg if not f["accepted"]),
        "positive_cases": len(faults) - len(neg),
        "positive_accepted": sum(1 for f in faults if f["expected_accepted"] and f["accepted"]),
        "all_outcomes_as_expected": all(f["outcome_as_expected"] for f in faults),
        "stored_provenance": {"model_hash_ok": prov[0] == mhC, "input_hash_ok": prov[1] == k32(f"image:{cid}".encode()),
                              "relayer": prov[3]},
    }
    print(json.dumps(out["fault_summary"], indent=1))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str))
    print("saved", p)


if __name__ == "__main__":
    main()
