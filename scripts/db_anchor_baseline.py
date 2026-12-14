#!/usr/bin/env python3
"""
db_anchor_baseline.py - the stronger centralized alternative asked for in review (Dec 2026 revision).

Extends db_baseline.py (B1 plain table, B2 signed hash-chained log) with:
  B3  signed log + external witnesses: every K records the operator signs the current chain head and
      sends it to three other organizations, who keep their own copies.
  B4  signed log + anchoring on the consortium ledger: every K records the chain head is written to the
      Besu network in a transaction (read back by the auditor from the regulator node).
For B3 and B4 it measures write latency (per record, and the checkpoint cost), and runs the tamper cases:
  T1-T4 as in db_baseline.py (the tampered record lies before the last checkpoint)
  T5  insider rewrites a record written AFTER the last checkpoint and re-signs (the exposure window)
  T6  insider never records a decision (omission) - no centralized design can detect this
An auditor who downloads the database checks the chain and signatures AND that the chain head at every
checkpoint equals the witnessed / anchored head.

Usage:  python scripts/db_anchor_baseline.py --besu      (B4 needs the Besu network running)
        python scripts/db_anchor_baseline.py             (B3 only)
        python scripts/db_anchor_baseline.py --multisig --out evidence/ledger/db_anchor_baseline_v3os.json
                                                         (B3 + B5: every record co-signed 2-of-3 by the V3 signer
                                                          keys, operator not a signer, witnessed every record)
"""
import argparse, hashlib, json, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_argv, sys.argv = sys.argv, sys.argv[:1]  # db_baseline reads sys.argv[1] on import
import db_baseline as DB  # noqa: E402
sys.argv = _argv
from eth_account import Account  # noqa: E402
from eth_account.messages import encode_defunct  # noqa: E402


class CheckpointDB(DB.ChainedDB):
    """Signed hash-chained log that publishes its head every K records to an external sink."""
    def __init__(self, path, K, sink):
        path = f"{path}.{time.time_ns()}"  # fresh file each time (Windows keeps the previous one locked)
        super().__init__(path); self.K, self.sink, self.n = K, sink, 0; self.cp_ms = []

    def write(self, kind, comp, payload, key=DB.OP):
        super().write(kind, comp, payload, key); self.n += 1
        if self.n % self.K == 0:
            t0 = time.perf_counter(); self.sink.publish(self.n, self.head); self.cp_ms.append((time.perf_counter() - t0) * 1000)

    def audit(self):
        ok, why = super().audit()
        if not ok: return ok, why
        heads = {i + 1: h for i, (h,) in enumerate(self.c.execute("SELECT h FROM rec ORDER BY id"))}
        for idx, h in self.sink.checkpoints():
            if heads.get(idx) != h: return False, f"chain head at record {idx} differs from the published checkpoint"
        return True, "chain, signatures and all published checkpoints verify"


class Witnesses:
    """Three other organizations each store the operator-signed head (separate stores)."""
    def __init__(self): self.stores = [[], [], []]

    def publish(self, idx, head):
        sig = Account.sign_message(encode_defunct(hexstr=head), DB.OP.key).signature.hex()
        for s in self.stores: s.append((idx, head, sig))

    def checkpoints(self):  # the auditor asks the witnesses; a checkpoint counts if a majority hold it
        return [(i, h) for (i, h, _) in self.stores[0] if sum((i, h) in [(a, b) for a, b, _ in s] for s in self.stores) >= 2]


class Anchor:
    """Writes the head to the consortium ledger as a zero-value transaction; auditor reads it back."""
    def __init__(self):
        from v2_bench_faults import Chain
        self.ch = Chain("besu", "http://127.0.0.1:8545", "http://127.0.0.1:8547"); self.tx = []

    def publish(self, idx, head):
        a = self.ch.deployer
        tx = {"to": a.address, "value": 0, "data": "0x" + idx.to_bytes(8, "big").hex() + head, "gas": 40000, "gasPrice": 0,
              "nonce": self.ch.next_nonce(a), "chainId": self.ch.chain_id}
        h = self.ch.w3.eth.send_raw_transaction(a.sign_transaction(tx).raw_transaction)
        self.ch.w3.eth.wait_for_transaction_receipt(h, timeout=180, poll_latency=0.05); self.tx.append(h)

    def checkpoints(self):
        out = []
        for h in self.tx:
            d = bytes(self.ch.w3_read.eth.get_transaction(h)["input"])
            out.append((int.from_bytes(d[:8], "big"), d[8:].hex()))
        return out


class MultisigWitnessedDB(CheckpointDB):
    """B5 (fairer baseline, Dec 2026 V3OS): signed log + per-record witnessing (K=1) where every record also
    carries 2-of-3 signatures from the same non-operator signer keys as V3 (scripts/v3_bench_faults.py
    SIGNER_SEEDS, key = keccak(seed)). The DB operator (DB.OP) is not one of the signers. The signers sign a
    digest of the record content (not of its chain position), as the V3 attestation digest binds the content."""
    THRESHOLD = 2

    def __init__(self, path, sink):
        from v3_bench_faults import SIGNER_SEEDS, k32  # read-only import: same signer keys as V3
        super().__init__(path, 1, sink)
        signers = sorted((Account.from_key(k32(sd)) for sd in SIGNER_SEEDS), key=lambda a: int(a.address, 16))
        self.registered = {s.address for s in signers}
        self.cosigners = signers[:2]  # = V3 Signers.nonop(): sorted non-operator signers, first two
        self.c.execute("ALTER TABLE rec ADD COLUMN msig TEXT")

    @staticmethod
    def cdigest(kind, comp, payload, ts):
        return hashlib.sha256(json.dumps(["IBS-DB-B5-cosign", kind, comp, payload, ts], sort_keys=True).encode()).hexdigest()

    def write(self, kind, comp, payload, key=DB.OP):
        super().write(kind, comp, payload, key)
        rid, p, ts = self.c.execute("SELECT id,payload,ts FROM rec ORDER BY id DESC LIMIT 1").fetchone()
        d = self.cdigest(kind, comp, p, ts)
        sigs = [Account.sign_message(encode_defunct(hexstr=d), s.key).signature.hex() for s in self.cosigners]
        self.c.execute("UPDATE rec SET msig=? WHERE id=?", (json.dumps(sigs), rid))

    def audit(self):
        ok, why = super().audit()
        if not ok: return ok, why
        for rid, kind, comp, p, ts, msig in self.c.execute("SELECT id,kind,component,payload,ts,msig FROM rec ORDER BY id"):
            d = encode_defunct(hexstr=self.cdigest(kind, comp, p, ts)); seen = set()
            for s in json.loads(msig or "[]"):
                try: a = Account.recover_message(d, signature=bytes.fromhex(s.removeprefix("0x")))
                except Exception: return False, f"record {rid}: unreadable co-signature"
                if a not in self.registered: return False, f"record {rid}: co-signature from an unregistered key"
                if a in seen: return False, f"record {rid}: same signer twice"
                seen.add(a)
            if len(seen) < self.THRESHOLD: return False, f"record {rid}: fewer than {self.THRESHOLD} valid co-signatures"
        return True, "chain, operator signatures, 2-of-3 co-signatures on every record and all witnessed heads verify"


def tamper(make):
    res = []
    def run(name, prep, n_rows=30):
        db = make()
        for i in range(n_rows // 3):
            for kind, payload in [("register", {"t": 1}), ("contamination", {"rejected": True}), ("disposition", {"decision": "DISPOSE", "reason": "orig"})]:
                db.write(kind, f"DB-{i}", payload)
        prep(db); ok, why = db.audit()
        res.append({"case": name, "detected_by_fresh_auditor": not ok, "audit": why})
    upd = lambda comp, val: (lambda db: db.c.execute("UPDATE rec SET payload=? WHERE component=? AND kind='disposition'", (json.dumps(val), comp)))
    run("T1 outsider edits a disposition (no operator key)", upd("DB-3", {"decision": "DISPOSE", "reason": "x"}))
    run("T2 insider edits a disposition, no re-signing", upd("DB-3", {"decision": "REUSE", "reason": "edited"}))
    run("T3 insider rewrites a past disposition and re-signs", lambda db: (upd("DB-3", {"decision": "REUSE", "reason": "rewritten"})(db), db.rebuild()))
    run("T4 insider deletes a batch rejection and rebuilds", lambda db: (db.c.execute("DELETE FROM rec WHERE component='DB-5' AND kind='contamination'"), db.rebuild()))
    run("T5 insider rewrites a record after the last checkpoint and re-signs",
        lambda db: (upd("DB-10", {"decision": "REUSE", "reason": "rewritten"})(db), db.rebuild()), n_rows=33)
    res.append({"case": "T6 insider never records a decision (omission)", "detected_by_fresh_auditor": False,
                "audit": "nothing to check: no centralized design can show that a record is missing"})
    return res


def latency(db, n):
    ms = []
    for i in range(n):
        for kind, payload in [("register", {"type": "wall_panel"}), ("hotspot", {"score": 95}), ("disposition", {"decision": "REUSE"})]:
            t0 = time.perf_counter(); db.write(kind, f"L-{i}", payload); ms.append((time.perf_counter() - t0) * 1000)
    ms_sorted = sorted(ms)
    plain = [m for m in ms if m < (statistics.median(ms) * 20)]
    return {"writes": len(ms), "median_ms": round(statistics.median(ms), 3), "p95_ms": round(ms_sorted[int(.95 * (len(ms) - 1))], 3),
            "mean_ms_including_checkpoints": round(statistics.mean(ms), 3),
            "checkpoint_ms_median": round(statistics.median(db.cp_ms), 2) if db.cp_ms else None, "checkpoints": len(db.cp_ms)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--besu", action="store_true"); ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--multisig", action="store_true", help="also run B5: 2-of-3 non-operator co-signatures per record, witnessed every record (K=1)")
    ap.add_argument("--out", help="output JSON path (default evidence/ledger/db_anchor_baseline.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--dbdir", help="directory for the SQLite files (default evidence/ledger)"); a = ap.parse_args()
    tmp = Path(__file__).resolve().parent.parent / "evidence" / "ledger"
    # refuse to replace a shipped evidence file unless --force is given
    p = Path(a.out) if a.out else tmp / "db_anchor_baseline.json"
    if p.exists() and not a.force: sys.exit(f"ERROR: {p} already exists; refusing to overwrite (use --force, or --out for a new path)")
    tmp.mkdir(parents=True, exist_ok=True)
    dbdir = Path(a.dbdir) if a.dbdir else tmp; dbdir.mkdir(parents=True, exist_ok=True)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "checkpoint_every_K_records": a.K}
    out["B3_signed_log_with_witnesses"] = {"latency": latency(CheckpointDB(str(dbdir / "b3.db"), a.K, Witnesses()), a.n),
                                           "tamper": tamper(lambda: CheckpointDB(str(dbdir / "b3t.db"), a.K, Witnesses()))}
    if a.besu:
        out["B4_signed_log_anchored_on_ledger"] = {"latency": latency(CheckpointDB(str(dbdir / "b4.db"), a.K, Anchor()), a.n),
                                                   "tamper": tamper(lambda: CheckpointDB(str(dbdir / "b4t.db"), a.K, Anchor()))}
    if a.multisig:
        out["B5_multisig_2of3_witnessed_every_record"] = {
            "settings": {"checkpoint_every_K_records": 1, "co_signature_threshold": 2, "registered_signers": 3,
                         "operator_is_signer": False, "signer_keys": "keccak(seed) for v3_bench_faults.SIGNER_SEEDS"},
            "latency": latency(MultisigWitnessedDB(str(dbdir / "b5.db"), Witnesses()), a.n),
            "tamper": tamper(lambda: MultisigWitnessedDB(str(dbdir / "b5t.db"), Witnesses()))}
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w" if a.force else "x") as f: f.write(json.dumps(out, indent=2))
    for k, v in out.items():
        if not k.startswith("B"): continue
        print(k, v["latency"])
        for t in v["tamper"]: print("   ", t["case"], "->", "DETECTED" if t["detected_by_fresh_auditor"] else "NOT detected", "|", t["audit"])
    print("saved", p)


if __name__ == "__main__":
    main()
