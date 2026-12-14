#!/usr/bin/env python3
"""
v3_property_tests.py - randomized property tests of GovernanceEngineV3 on an in-memory EVM (eth-tester).

Each test drives the contract with a long random sequence of calls and compares every outcome with a
small reference model written from the specification. Any disagreement is a failure. Properties:

  P1 administration: a configuration change takes effect if and only if two distinct administrators
     approved the identical call (same data and salt) under the current configuration; nothing else
     changes the configuration.
  P2 submission: a submission is accepted if and only if the relayer is registered, every signature is
     from a registered signer, signers are sorted and distinct, at least k signatures come from signers
     other than the channel's operator, the digest is unused, the observation is fresh and not more than
     60 s ahead, and the model is approved. In particular, no digest is ever accepted twice and a revoked
     signer never counts.
  P5 one-shot disposition: a disposition for a component that already has one is rejected (even with a fresh,
     otherwise valid attestation), and the stored disposition record (decision, reason, recordedAt, model hash,
     input hash, observation time, relayer) never changes once written.

It also reports which require statements of the contract were triggered across these tests.
Usage:  python scripts/v3_property_tests.py --steps 400 --seed 1 [--out path.json] [--force]
Output: outputs/property_tests/v3_property_tests_v2_seed<seed>.json, or --out (refuses to overwrite unless --force is given)
"""
from __future__ import annotations
import argparse, json, random, re, time
from pathlib import Path
from eth_abi import encode as abi_encode
from eth_account import Account
from web3 import Web3

import v3_bench_faults as B

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="output JSON path; default outputs/property_tests/v3_property_tests_v2_seed<seed>.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    a = ap.parse_args()
    # refuse to replace an existing output file unless --force is given
    op = Path(a.out) if a.out else HERE.parent / "outputs" / "property_tests" / f"v3_property_tests_v2_seed{a.seed}.json"
    if op.exists() and not a.force:
        raise SystemExit(f"ERROR: {op} already exists; refusing to overwrite (use --force, or --out for a new path)")
    rnd = random.Random(a.seed)
    ch = B.Chain("tester", None); S = B.Signers(ch)
    M, R, G, X = ch.orgs["manufacturer"], ch.orgs["recycler"], ch.orgs["regulator"], ch.attacker
    admins = [M, R, G]; everyone = admins + [X]
    mh = [B.k32(f"model{i}".encode()) for i in range(3)]
    reg, _ = ch.deploy("ComponentRegistry")
    v3, _ = ch.deploy("GovernanceEngineV3", reg.address, 3600, [x.address for x in admins], 2,
                      [s.address for s in S.signers], 2, [x.address for x in admins], [mh[0]],
                      [S.op[c].address for c in (1, 2, 3)])
    enc = (lambda fn, args: v3.encode_abi(fn, args=args)) if hasattr(v3, "encode_abi") else (lambda fn, args: v3.encodeABI(fn_name=fn, args=args))
    reasons = {}

    def call(fn, acct):
        try:
            fn.call({"from": acct.address, "gas": 3_000_000})
        except Exception as e:
            m = re.search(r"V3: [^'\"]+", str(e)); r = m.group(0) if m else str(e)[:60]
            reasons[r] = reasons.get(r, 0) + 1
            return False
        rc, _ = ch.send(fn, acct, gas=3_000_000)
        return rc.status == 1

    # ---------------- P1: administration ----------------
    changes = [("setModelApproval", [mh[1], True]), ("setModelApproval", [mh[1], False]), ("setModelApproval", [mh[2], True]),
               ("setMaxAge", [1800]), ("setMaxAge", [3600]), ("setRelayer", [X.address, True]), ("setRelayer", [X.address, False]),
               ("setThreshold", [3]), ("setThreshold", [2]),
               ("setSigner", [S.extra.address, True]), ("setSigner", [S.extra.address, False])]
    model = {"nonce": 0, "pending": {}, "approved": {mh[0].hex(): True}, "maxAge": 3600, "relayerX": False, "threshold": 2, "extra": False}
    def reachable(k, extra):
        act = [x.address for x in S.signers] + ([S.extra.address] if extra else [])
        return all(sum(1 for x in act if x != S.op[c].address) >= k for c in (1, 2, 3))
    p1_thr_exec = {2: 0, 3: 0}; p1_signer_exec = 0; p1_thr_changed = 0
    p1_fail = 0; p1_exec = 0
    for step in range(a.steps):
        who = rnd.choice(everyone); fn, args = rnd.choice(changes); salt = rnd.randrange(2)
        data = enc(fn, args)
        key = (model["nonce"], data, salt)
        ok = call(v3.functions.approveAdminCall(data, salt), who)
        # reference model
        exp_ok = who in admins and who.address not in model["pending"].get(key, set())
        will_exec = exp_ok and len(model["pending"].get(key, set())) + 1 >= 2
        if will_exec:   # a change is refused if it would leave no quorum without the operator on some channel
            k_after = args[0] if fn == "setThreshold" else model["threshold"]
            ex_after = args[1] if fn == "setSigner" else model["extra"]
            if not reachable(k_after, ex_after):
                exp_ok = False; will_exec = False
        if exp_ok:
            model["pending"].setdefault(key, set()).add(who.address)
        if will_exec:
            p1_exec += 1; model["nonce"] += 1
            if fn == "setModelApproval": model["approved"][args[0].hex()] = args[1]
            if fn == "setMaxAge": model["maxAge"] = args[0]
            if fn == "setRelayer": model["relayerX"] = args[1]
            if fn == "setThreshold":
                if model["threshold"] != args[0]: p1_thr_changed += 1
                model["threshold"] = args[0]; p1_thr_exec[args[0]] += 1
            if fn == "setSigner": model["extra"] = args[1]; p1_signer_exec += 1
        state_ok = (ok == exp_ok and v3.functions.configNonce().call() == model["nonce"]
                    and v3.functions.maxAge().call() == model["maxAge"]
                    and v3.functions.isRelayer(X.address).call() == model["relayerX"]
                    and v3.functions.threshold().call() == model["threshold"]
                    and v3.functions.isSigner(S.extra.address).call() == model["extra"]
                    and all(v3.functions.approvedModel(m).call() == model["approved"].get(m.hex(), False) for m in mh))
        if not state_ok:
            p1_fail += 1; print("P1 mismatch at step", step, fn, args, who.address, ok, exp_ok)
    print(f"P1 administration: {a.steps} random approvals, {p1_exec} executed changes, mismatches {p1_fail}")
    # restore a known configuration for P2: model 0 approved, X not a relayer, maxAge 3600, threshold 2
    def force(fn, args):
        s = rnd.randrange(10**9); d = enc(fn, args)
        ch.send(v3.functions.approveAdminCall(d, s), M); ch.send(v3.functions.approveAdminCall(d, s), R)
    force("setRelayer", [X.address, False]); force("setMaxAge", [3600]); force("setModelApproval", [mh[0], True])
    if v3.functions.threshold().call() != 2: force("setThreshold", [2])
    if v3.functions.isSigner(S.extra.address).call(): force("setSigner", [S.extra.address, False])
    for m in mh[1:]:
        if v3.functions.approvedModel(m).call(): force("setModelApproval", [m, False])
    assert not any(v3.functions.approvedModel(m).call() for m in mh[1:]) and v3.functions.approvedModel(mh[0]).call()

    # ---------------- P2: submissions ----------------
    pool = list(S.signers) + [S.attacker, S.extra]
    active = {s.address: True for s in S.signers}; active[S.attacker.address] = False; active[S.extra.address] = False
    used = set(); history = []
    p2_fail = 0; acc = 0; rej = 0; unscored = 0; constructed_valid = 0
    decided = {}            # component id -> stored record, as read right after the first (accepting) write
    p5 = {"repeat_attempts_fresh_attestation": 0, "repeat_attempts_otherwise_valid": 0,
          "repeat_rejected_already_recorded": 0, "repeat_accepted": 0,
          "exact_replays_for_decided_component": 0, "record_checks": 0, "record_mismatches": 0}
    def record(cid_):
        return tuple(v3.functions.getDisposition(cid_).call()) + tuple(v3.functions.getDispositionProvenance(cid_).call())
    def check_record(cid_):
        p5["record_checks"] += 1
        rec = record(cid_)
        ok_ = rec == decided[cid_] if cid_ in decided else rec[3] is False
        if not ok_:
            p5["record_mismatches"] += 1; print("P5 record mismatch", cid_, rec, decided.get(cid_))
    for step in range(a.steps):
        r = rnd.random()
        if r < 0.06:   # toggle a signer through the administrators (keeping a reachable quorum)
            s = rnd.choice([x for x in pool if x is not S.attacker]); new = not active[s.address]
            nact = dict(active); nact[s.address] = new
            reachable = all(sum(1 for x in pool if nact[x.address] and x.address != S.op[c].address) >= 2 for c in (1, 2, 3))
            if reachable:
                force("setSigner", [s.address, new]); active = nact
            continue
        channel = rnd.choice([1, 3]); cid = f"P{step}"
        repeat = False
        if history and rnd.random() < 0.15:          # replay an earlier attestation exactly
            channel, cid, payload, att, relayer, dg, _ = rnd.choice(history); relayer = rnd.choice([M, R, G])
            if channel == 3 and cid in decided: p5["exact_replays_for_decided_component"] += 1
        else:
            if channel == 3 and decided and rnd.random() < 0.25:   # a new disposition for an already-decided component
                cid = rnd.choice(sorted(decided)); repeat = True; p5["repeat_attempts_fresh_attestation"] += 1
            if (rnd.random() < 0.75) if repeat else (rnd.random() < 0.45):   # built to be valid, so that accepting paths are exercised often
                cand = [x for x in pool if active[x.address] and x.address != S.op[channel].address]
                signers = rnd.sample(cand, 2); sort = True; obs = int(time.time()); m = mh[0]; constructed_valid += 1; vb = True
            else:
                vb = False; k = rnd.choice([1, 2, 2, 3])
                signers = rnd.sample(pool, k)
                sort = rnd.random() > 0.08
                obs = int(time.time()) + rnd.choice([0, 0, 0, -30, 45, -5000, 600])
                m = rnd.choice([mh[0], mh[0], mh[0], mh[1]])
            payload = ((rnd.choice(["REUSE", "RECYCLE", "LANDFILL"]) if repeat else "REUSE", f"r{step}") if channel == 3
                       else (True, step))
            ph = B.ph_disp(*payload) if channel == 3 else B.ph_bool_uint(*payload)
            att = S.att(v3, channel, cid, ph, m, obs=obs, signers=signers, sort=sort)
            relayer = rnd.choice([M, R, G]) if vb else rnd.choice([M, R, G, G, X])
            dg = S.digest(v3.address, channel, cid, ph, m, B.k32(f"image:{cid}".encode()), obs, S.nonce)
            sig_list = sorted(signers, key=lambda x: int(x.address, 16)) if sort else signers
            history.append((channel, cid, payload, att, relayer, dg))
            history[-1] = history[-1] + ((sig_list, obs, m),)
        entry = [h for h in history if h[3] == att][0]
        sig_list, obs, m = entry[6]
        fn = (v3.functions.submitDisposition(cid, payload[0], payload[1], att) if channel == 3
              else v3.functions.submitHotspotForecast(cid, payload[0], payload[1], att))
        now = ch.now()
        addrs = [x.address for x in sig_list]
        exp = (relayer is not X
               and all(active[x] for x in addrs)
               and all(int(addrs[i], 16) < int(addrs[i + 1], 16) for i in range(len(addrs) - 1))
               and sum(1 for x in addrs if x != S.op[channel].address) >= 2
               and dg not in used
               and obs <= now + 61 and now <= obs + 3600
               and m == mh[0])
        if channel == 3 and cid in decided:
            if repeat and exp: p5["repeat_attempts_otherwise_valid"] += 1
            exp = False                                  # one-shot: a decided component cannot be decided again
        n_rec = reasons.get("V3: disposition already recorded", 0)
        ok = call(fn, relayer)
        if repeat:
            if ok: p5["repeat_accepted"] += 1
            if reasons.get("V3: disposition already recorded", 0) > n_rec: p5["repeat_rejected_already_recorded"] += 1
        boundary = abs(obs - (now + 60)) <= 3 or abs(now - (obs + 3600)) <= 3
        if boundary: unscored += 1
        if ok != exp and not boundary:
            p2_fail += 1
            print("P2 mismatch at step", step, ok, exp, "relayerX", relayer is X, "active", [active[x] for x in addrs],
                  "onchain", [v3.functions.isSigner(x).call() for x in addrs], "nonop", sum(1 for x in addrs if x != S.op[channel].address),
                  "used", dg in used, "fresh", obs - now, "model", m == mh[0], "sorted", addrs == sorted(addrs, key=lambda z: int(z, 16)))
        if ok: used.add(dg); acc += 1
        else: rej += 1
        if channel == 3:
            if ok and cid not in decided:
                rec = record(cid)
                if not (rec[0] == payload[0] and rec[1] == payload[1] and rec[3] is True):
                    p5["record_mismatches"] += 1; print("P5 first write mismatch", cid, rec, payload)
                decided[cid] = rec
            else:
                check_record(cid)
        if step % 100 == 99:
            for c_ in sorted(decided): check_record(c_)
    for c_ in sorted(decided): check_record(c_)
    print(f"P2 submission: {acc} accepted, {rej} rejected, mismatches {p2_fail}")
    print(f"P5 one-shot disposition: {len(decided)} components decided, {p5}")

    # ---------------- P3: edge cases for the remaining input checks ----------------
    def deploy_expect_fail(*args):
        c = ch.w3.eth.contract(abi=B.ART["contracts"]["GovernanceEngineV3"]["abi"], bytecode=B.ART["contracts"]["GovernanceEngineV3"]["bytecode"])
        try:
            tx = c.constructor(*args).build_transaction({"from": M.address, "gas": 8_000_000, "nonce": ch.w3.eth.get_transaction_count(M.address)})
            ch.w3.eth.call({"from": M.address, "data": tx["data"], "gas": 8_000_000})
        except Exception as e:
            mm = re.search(r"V3: [^'\"]+", str(e)); r = mm.group(0) if mm else str(e)[:60]
            reasons[r] = reasons.get(r, 0) + 1
    base = [reg.address, 3600, [x.address for x in admins], 2, [s.address for s in S.signers[:3]], 2, [x.address for x in admins], [mh[0]], [S.op[c].address for c in (1, 2, 3)]]
    for i, v in [(0, "0x" + "00" * 20), (3, 1), (2, [M.address, M.address, R.address]), (5, 0), (8, [S.op[1].address])]:
        bad = list(base); bad[i] = v; deploy_expect_fail(*bad)
    def admin_fail(fn, args):
        d = enc(fn, args); s_ = rnd.randrange(10**9)
        ch.send(v3.functions.approveAdminCall(d, s_), M); call(v3.functions.approveAdminCall(d, s_), R)
    zero = "0x" + "00" * 20
    for fn, args in [("setThreshold", [0]), ("setChannelOperator", [4, M.address]), ("setRelayer", [zero, True]),
                     ("setSigner", [zero, True]), ("setAdmin", [zero, True]), ("setAdminThreshold", [1])]:
        admin_fail(fn, args)
    ph = B.ph_disp("REUSE", "edge"); good = S.att(v3, 3, "E1", ph, mh[0])
    from eth_abi import decode as abi_decode
    m_, i_, o_, n_, sg = abi_decode(B.ATT_TYPES, good)
    for mutate in (lambda x: x[:64], lambda x: x[:64] + bytes([29]), lambda x: bytes(32) + x[32:]):
        call(v3.functions.submitDisposition("E1", "REUSE", "edge", abi_encode(B.ATT_TYPES, [m_, i_, o_, n_, [mutate(sg[0]), sg[1]]])), M)
    # ---------------- P4: freshness boundaries (max age and future skew, +-1 s) ----------------
    # The chain is moved ahead of the wall clock so that each new block's timestamp is the previous one plus 1 s,
    # which makes the timestamp of the block that will include a transaction exactly predictable.
    tester = ch.w3.provider.ethereum_tester
    tester.time_travel(int(time.time()) + 200000)
    p4 = []; p4_fail = 0
    max_age = v3.functions.maxAge().call(); skew = v3.functions.MAX_FUTURE_SKEW().call()
    for kind, d in [("age", -1), ("age", 0), ("age", 1), ("skew", -1), ("skew", 0), ("skew", 1)]:
        T = ch.now() + 1                                   # timestamp of the block that will include the submission
        obs = (T - max_age + d) if kind == "age" else (T + skew + d)
        cid = f"P4-{kind}-{d}"
        ph = B.ph_disp("REUSE", cid); att = S.att(v3, 3, cid, ph, mh[0], obs=obs, signers=[x for x in (list(S.signers) + [S.extra]) if x.address != S.op[3].address and v3.functions.isSigner(x.address).call()][:2])
        exp = (T <= obs + max_age) and (obs <= T + skew)
        r = None
        try:
            rc, _ = ch.send(v3.functions.submitDisposition(cid, "REUSE", cid, att), M, gas=3_000_000); ok = rc.status == 1
            blk = ch.w3.eth.get_block(rc.blockNumber).timestamp
        except Exception as e:
            ok = False; blk = ch.now()
            mm = re.search(r"V3: [^'\"]+", str(e)); r = mm.group(0) if mm else str(e)[:60]
            reasons[r] = reasons.get(r, 0) + 1
        p4.append(dict(kind=kind, offset_s=d, block_ts=blk, predicted_ts=T, expected=exp, accepted=ok, revert=(r if not ok else None)))
        if ok != exp or blk != T: p4_fail += 1
    print("P4 boundaries:", p4, "mismatches", p4_fail)

    src = (HERE.parent / "contracts" / "src" / "GovernanceEngineV3.sol")
    src = src if src.exists() else HERE / "GovernanceEngineV3.sol"
    req = sorted(set(re.findall(r'"(V3: [^"]+)"', src.read_text())))
    seen = set(reasons)
    try:
        fm = json.loads((HERE.parent / "evidence" / "oracle" / "bench_faults_v3_tester.json").read_text())
        for f in fm["fault_injection"]:
            if f["revert_reason"]:
                mm = re.search(r"V3: [^'\"\)]+", f["revert_reason"]); seen.add(mm.group(0).strip() if mm else "")
    except Exception:
        pass
    covered = [r for r in req if any(r == s.strip() for s in seen)]
    out = {"steps": a.steps, "seed": a.seed,
           "P1": {"random_approvals": a.steps, "executed_changes": p1_exec, "threshold_changes_executed": p1_thr_exec,
                  "signer_changes_executed": p1_signer_exec, "threshold_changes_that_changed_k": p1_thr_changed, "mismatches": p1_fail},
           "P2": {"submissions": acc + rej, "accepted": acc, "rejected": rej, "unscored_near_freshness_limit": unscored,
                  "constructed_valid": constructed_valid, "mismatches": p2_fail},
           "P5_one_shot_disposition": dict(p5, components_decided=len(decided)),
           "P4_freshness_boundaries": {"cases": p4, "mismatches": p4_fail},
           "revert_reasons_seen_in_property_tests": reasons,
           "require_statements": len(req), "require_statements_triggered": len(covered),
           "not_triggered": [r for r in req if r not in covered]}
    out["artifact"] = __import__("os").environ.get("V3_ARTIFACT", "contracts_artifact_v3.json")
    op.parent.mkdir(parents=True, exist_ok=True)
    with open(op, "w" if a.force else "x") as fh: fh.write(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "revert_reasons_seen_in_property_tests"}, indent=1))


if __name__ == "__main__":
    main()
