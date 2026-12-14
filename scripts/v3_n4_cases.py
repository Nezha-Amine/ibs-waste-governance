"""
v3_n4_cases.py - GovernanceEngineV3 in the recommended configuration: four signers (manufacturer,
recycler, regulator, contractor QC), threshold k = 2, operator exclusion, 2-of-3 administrators.

Runs on the in-memory EVM (--backend tester) or on the Besu network (--backend besu).
Cases:
  * the designed fault matrix (A1-A16 equivalents) repeated at n = 4
  * absence: each of the four signers absent in turn, on each channel -> record must still commit
  * collusion: operator + one blind signer -> rejected (as A2, at n = 4)
  * revocation of a compromised signer without adding a replacement -> executes; channels still commit;
    a second revocation (which would leave a channel without quorum) -> refused
  * pair hash on the disposition channel: the approved model hash is keccak(detector hash, rule hash);
    A25 = pair with an unapproved detector -> rejected; rule hash alone -> rejected
"""
from __future__ import annotations
import argparse, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from eth_abi import encode as abi_encode, decode as abi_decode
from web3.exceptions import ContractLogicError
import v3_bench_faults as B
from v3_bench_faults import k32, ph_bool_uint, ph_disp, high_s, ATT_TYPES, POC


def pair_hash(det: bytes, rule: bytes) -> bytes:
    return k32(abi_encode(["bytes32", "bytes32"], [det, rule]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["besu", "tester"], default="tester")
    ap.add_argument("--rpc", default=os.environ.get("MANUFACTURER_RPC", "http://127.0.0.1:8545"))
    ap.add_argument("--max-age", type=int, default=3600)
    ap.add_argument("--out", default=None, help="output JSON path (default evidence/oracle/v3_n4_cases_<backend>.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    # refuse to replace a shipped evidence file unless --force is given
    p = Path(a.out) if a.out else POC / "evidence" / "oracle" / f"v3_n4_cases_{a.backend}.json"
    if not p.is_absolute():
        p = POC / p
    if p.exists() and not a.force:
        sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new path)")
    ch = B.Chain(a.backend, a.rpc)
    M, R, G = ch.orgs["manufacturer"], ch.orgs["recycler"], ch.orgs["regulator"]
    S = B.Signers(ch)
    S.signers = sorted(S.signers + [S.extra], key=lambda x: int(x.address, 16))   # n = 4 from deployment
    name = {S.named[k].address: k for k in S.named}; name[S.extra.address] = "contractor"
    mhA, mhB, mhC = k32(b"stage_a:xgboost_tuned"), k32(b"stage_b:best_v2.pt"), k32(b"stage_c:stage_c_disposition_v3.py")
    mhP = pair_hash(mhB, mhC)                                  # approved (detector, rule file) pair
    reg, _ = ch.deploy("ComponentRegistry")
    admins = [M.address, R.address, G.address]
    v3, gdep = ch.deploy("GovernanceEngineV3", reg.address, a.max_age, admins, 2, [s.address for s in S.signers], 2,
                         admins, [mhA, mhB, mhP], [S.op[c].address for c in (1, 2, 3)])
    print(f"backend={a.backend} chain_id={ch.chain_id} signers={len(S.signers)} k=2")
    enc = (lambda fn, args: v3.encode_abi(fn, args=args)) if hasattr(v3, "encode_abi") else (lambda fn, args: v3.encodeABI(fn_name=fn, args=args))
    tag = f"N4{int(time.time())}"; res = []
    dec, rs = "REUSE", "Condition 0.82; provenance favourable"
    mh_of = {1: mhA, 2: mhB, 3: mhP}
    def payload(c): return {1: ph_bool_uint(True, 95), 2: ph_bool_uint(True, 48), 3: ph_disp(dec, rs)}[c]
    def fn_of(c, cid, att, d=dec, r=rs):
        return {1: lambda: v3.functions.submitHotspotForecast(cid, True, 95, att),
                2: lambda: v3.functions.submitContaminationVerdict(cid, True, 48, att),
                3: lambda: v3.functions.submitDisposition(cid, d, r, att)}[c]()
    def attempt(fn, acct):
        try:
            fn.call({"from": acct.address, "gas": 1_500_000})
        except ContractLogicError as e:
            return False, str(e)[:160]
        except Exception as e:
            if "revert" in str(e).lower(): return False, str(e)[:160]
        r, _ = ch.send(fn, acct, gas=1_500_000)
        return r.status == 1, None if r.status == 1 else "reverted on-chain"
    def record(group, case, expect, out):
        acc, reason = out
        res.append({"group": group, "case": case, "accepted": acc, "expected_accepted": expect,
                    "outcome_as_expected": acc == expect, "revert_reason": reason})
        print(f"  {'OK ' if acc == expect else 'BAD'} {group:22s} {case:70s} accepted={acc}")
    def nonop_active(c, absent=()):
        return sorted([s for s in S.signers if s.address != S.op[c].address and s.address not in S.revoked
                       and s.address not in absent], key=lambda x: int(x.address, 16))
    relay = {1: M, 2: G, 3: R}

    # --- positive controls: every channel, any two non-operator signers
    for c in (1, 2, 3):
        cid = f"{tag}-pc{c}"
        record("positive_control", f"channel {c}: two non-operator signers", True,
               attempt(fn_of(c, cid, S.att(v3, c, cid, payload(c), mh_of[c], signers=nonop_active(c)[:2])), relay[c]))
    # --- absence: each signer absent in turn on each channel
    for s in S.signers:
        for c in (1, 2, 3):
            cid = f"{tag}-ab-{name[s.address]}-{c}"
            signers = nonop_active(c, absent=(s.address,))[:2]
            record("signer_absent", f"{name[s.address]} absent, channel {c}: remaining non-operators sign", True,
                   attempt(fn_of(c, cid, S.att(v3, c, cid, payload(c), mh_of[c], signers=signers)), relay[c]))
    # --- collusion: operator + one blind signer, each channel
    for c in (1, 2, 3):
        cid = f"{tag}-col{c}"
        record("collusion", f"channel {c}: operator key + one non-operator signer", False,
               attempt(fn_of(c, cid, S.att(v3, c, cid, payload(c), mh_of[c], signers=[S.op[c], nonop_active(c)[0]])), relay[c]))
    # --- fault matrix subset at n = 4 (disposition channel, as in the designed cases)
    cid = f"{tag}-F"; D = payload(3); sub = lambda c_, att, d=dec, r=rs: v3.functions.submitDisposition(c_, d, r, att)
    good = S.att(v3, 3, cid, D, mhP, signers=nonop_active(3)[:2])
    record("positive_control", "disposition, pair hash approved", True, attempt(sub(cid, good), R))
    record("compromised_key", "relayer + ONE signer key", False, attempt(sub(cid + "-1", S.att(v3, 3, cid + "-1", D, mhP, signers=[nonop_active(3)[0]])), R))
    record("compromised_key", "relayer + attacker-made signature", False, attempt(sub(cid + "-1b", S.att(v3, 3, cid + "-1b", D, mhP, signers=[S.attacker, nonop_active(3)[0]])), R))
    record("compromised_key", "unregistered account submits", False, attempt(sub(cid + "-1c", S.att(v3, 3, cid + "-1c", D, mhP, signers=nonop_active(3)[:2])), ch.attacker))
    record("replay", "identical resubmission", False, attempt(sub(cid, good), M))
    record("replay", "cross-chain attestation", False, attempt(sub(cid + "-z", S.att(v3, 3, cid + "-z", D, mhP, signers=nonop_active(3)[:2], chain_id=ch.chain_id + 1)), R))
    record("stale_input", "observation 2 h old", False, attempt(sub(cid + "-s", S.att(v3, 3, cid + "-s", D, mhP, signers=nonop_active(3)[:2], obs=ch.now() - 7200)), R))
    record("stale_input", "observation 1 h in the future", False, attempt(sub(cid + "-s2", S.att(v3, 3, cid + "-s2", D, mhP, signers=nonop_active(3)[:2], obs=ch.now() + 3600)), R))
    base = S.att(v3, 3, cid + "-hs", D, mhP, signers=nonop_active(3)[:2]); mh_, ih_, o_, n_, sg = abi_decode(ATT_TYPES, base)
    record("signature_encoding", "high-s signature", False, attempt(sub(cid + "-hs", abi_encode(ATT_TYPES, [mh_, ih_, o_, n_, [high_s(sg[0]), sg[1]]])), R))
    record("signature_encoding", "same signature twice", False, attempt(sub(cid + "-hs", abi_encode(ATT_TYPES, [mh_, ih_, o_, n_, [sg[0], sg[0]]])), R))
    a_in = S.att(v3, 3, cid + "-in", D, mhP, signers=nonop_active(3)[:2], ih=k32(b"image-A")); mh_, ih_, o_, n_, sg = abi_decode(ATT_TYPES, a_in)
    record("input_binding", "signatures over image A with hash of image B", False, attempt(sub(cid + "-in", abi_encode(ATT_TYPES, [mh_, k32(b"image-B"), o_, n_, sg])), R))
    record("payload_tampering", "signed REUSE submitted as DISPOSE", False, attempt(sub(cid + "-p", S.att(v3, 3, cid + "-p", D, mhP, signers=nonop_active(3)[:2]), d="DISPOSE"), R))
    # --- pair hash
    record("model_pair", "A25: pair hash with an unapproved detector (rule file approved)", False,
           attempt(sub(cid + "-pd", S.att(v3, 3, cid + "-pd", D, pair_hash(k32(b"stage_b:unapproved.pt"), mhC), signers=nonop_active(3)[:2])), R))
    record("model_pair", "rule-file hash alone (detector not bound)", False,
           attempt(sub(cid + "-pr", S.att(v3, 3, cid + "-pr", D, mhC, signers=nonop_active(3)[:2])), R))
    # --- revocation of a compromised signer without a replacement
    salt = int(time.time())
    victim = S.extra                       # the contractor key is declared compromised
    pre = S.att(v3, 3, cid + "-rv", D, mhP, signers=[victim, [s for s in nonop_active(3) if s.address != victim.address][0]])
    rv = enc("setSigner", [victim.address, False])
    ch.send(v3.functions.approveAdminCall(rv, salt), M); r, _ = ch.send(v3.functions.approveAdminCall(rv, salt), G)
    executed = r.status == 1 and not v3.functions.isSigner(victim.address).call()
    S.revoked.add(victim.address)
    record("revocation", "2-of-3 administrators revoke a compromised signer, no replacement: executed", True, (executed, None))
    record("revocation", "attestation including the revoked signer", False, attempt(sub(cid + "-rv", pre), R))
    for c in (1, 2, 3):
        cid2 = f"{tag}-ar{c}"
        record("revocation", f"after revocation, channel {c} commits with remaining signers", True,
               attempt(fn_of(c, cid2, S.att(v3, c, cid2, payload(c), mh_of[c], signers=nonop_active(c)[:2])), relay[c]))
    v2nd = [s for s in S.signers if s.address not in S.revoked][0]
    rv2 = enc("setSigner", [v2nd.address, False])
    ch.send(v3.functions.approveAdminCall(rv2, salt + 1), M)
    record("revocation", "second revocation (would leave a channel below quorum): refused", False,
           attempt(v3.functions.approveAdminCall(rv2, salt + 1), G))

    neg = [x for x in res if not x["expected_accepted"]]
    summary = {"cases": len(res), "negative": len(neg), "negative_rejected": sum(not x["accepted"] for x in neg),
               "positive": len(res) - len(neg), "positive_accepted": sum(x["accepted"] for x in res if x["expected_accepted"]),
               "all_as_expected": all(x["outcome_as_expected"] for x in res)}
    by = {}
    for x in res:
        g = by.setdefault(x["group"], [0, 0]); g[0] += 1; g[1] += x["outcome_as_expected"]
    summary["by_group"] = {k: f"{v[1]}/{v[0]}" for k, v in by.items()}
    print(json.dumps(summary, indent=1))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "backend": a.backend,
                             "chain_id": ch.chain_id, "signers": {s.address: name[s.address] for s in S.signers},
                             "pair_hash": "keccak256(abi.encode(detectorHash, ruleFileHash))",
                             "summary": summary, "cases": res}, indent=2, default=str))
    print("saved", p)


if __name__ == "__main__":
    main()
