#!/usr/bin/env python3
"""
db_baseline.py - centralized-database baseline for the governance layer (Nov 2026 revision).

Implements the same governance operations as the smart contracts (register component,
hotspot forecast, contamination verdict, disposition, certificate) on two centralized designs:

  B1  plain relational table (SQLite), single operator.
  B2  hardened centralized log: append-only, hash-chained records, each signed by the
      operator's ECDSA key (secp256k1, same curve as Ethereum accounts). This is the strongest
      common single-operator design.

For each design it measures write and read latency (n per operation) and then runs four
tamper scenarios, recording whether an independent auditor who downloads the database
afterwards can detect the change:

  T1  outsider edits a stored disposition without the operator key
  T2  insider (operator) edits a stored disposition and does not re-sign
  T3  insider rewrites a past disposition, recomputes the hash chain and re-signs everything
  T4  insider deletes a record and rebuilds the chain

An auditor who kept an earlier copy of the head hash would detect T3/T4; the scenario
assumes a fresh auditor, which is the usual case for a regulator inspecting records later.
Usage:  python scripts/db_baseline.py [N] [--out PATH] [--force] [--dbdir DIR]
Output: db_baseline_results.json in the current folder, or --out PATH (refuses to overwrite
an existing file unless --force is given)
Scratch SQLite files: b1.db, b1t.db, b2.db, b2t.db in the system temporary folder
(tempfile.gettempdir(), /tmp on Linux), or in --dbdir DIR
"""
import argparse, hashlib, json, os, sqlite3, statistics, sys, tempfile, time
from eth_account import Account
from eth_account.messages import encode_defunct

N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 100
OP = Account.from_key(hashlib.sha256(b"ibs-db-operator").digest())
ATTACK = Account.from_key(hashlib.sha256(b"ibs-db-outsider").digest())


def summarize(ms):
    ms = sorted(ms)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 3), "p95_ms": round(ms[int(.95 * (len(ms) - 1))], 3),
            "mean_ms": round(statistics.mean(ms), 3)}


# ---------------- B1: plain table ----------------
class PlainDB:
    def __init__(self, path):
        if os.path.exists(path): os.remove(path)
        self.c = sqlite3.connect(path, isolation_level=None)
        self.c.execute("PRAGMA journal_mode=WAL"); self.c.execute("PRAGMA synchronous=FULL")
        self.c.execute("CREATE TABLE rec(id INTEGER PRIMARY KEY, kind TEXT, component TEXT, payload TEXT, ts REAL)")

    def write(self, kind, comp, payload):
        self.c.execute("INSERT INTO rec(kind,component,payload,ts) VALUES(?,?,?,?)", (kind, comp, json.dumps(payload), time.time()))

    def read(self, comp):
        return self.c.execute("SELECT kind,payload FROM rec WHERE component=?", (comp,)).fetchall()

    def audit(self):
        return True, "no integrity mechanism: any content is accepted"


# ---------------- B2: hash-chained signed log ----------------
class ChainedDB(PlainDB):
    def __init__(self, path):
        super().__init__(path)
        self.c.execute("ALTER TABLE rec ADD COLUMN prev TEXT"); self.c.execute("ALTER TABLE rec ADD COLUMN h TEXT")
        self.c.execute("ALTER TABLE rec ADD COLUMN sig TEXT")
        self.head = "0" * 64

    @staticmethod
    def digest(prev, kind, comp, payload, ts):
        return hashlib.sha256(json.dumps([prev, kind, comp, payload, ts], sort_keys=True).encode()).hexdigest()

    def write(self, kind, comp, payload, key=OP):
        ts = time.time(); p = json.dumps(payload); h = self.digest(self.head, kind, comp, p, ts)
        sig = Account.sign_message(encode_defunct(hexstr=h), key.key).signature.hex()
        self.c.execute("INSERT INTO rec(kind,component,payload,ts,prev,h,sig) VALUES(?,?,?,?,?,?,?)", (kind, comp, p, ts, self.head, h, sig))
        self.head = h

    def audit(self):
        prev = "0" * 64
        for kind, comp, p, ts, pv, h, sig in self.c.execute("SELECT kind,component,payload,ts,prev,h,sig FROM rec ORDER BY id"):
            if pv != prev: return False, "broken hash link"
            if self.digest(pv, kind, comp, p, ts) != h: return False, "record content does not match its hash"
            if Account.recover_message(encode_defunct(hexstr=h), signature=bytes.fromhex(sig.removeprefix("0x"))) != OP.address:
                return False, "signature not from the operator"
            prev = h
        return True, "chain and all operator signatures verify"

    def rebuild(self, key=OP):
        rows = self.c.execute("SELECT id,kind,component,payload,ts FROM rec ORDER BY id").fetchall()
        prev = "0" * 64
        for rid, kind, comp, p, ts in rows:
            h = self.digest(prev, kind, comp, p, ts)
            sig = Account.sign_message(encode_defunct(hexstr=h), key.key).signature.hex()
            self.c.execute("UPDATE rec SET prev=?,h=?,sig=? WHERE id=?", (prev, h, sig, rid)); prev = h
        self.head = prev


def workload(db):
    lat = {k: [] for k in ["register", "hotspot", "contamination", "disposition", "certificate", "query"]}
    for i in range(N):
        cid = f"DB-{i}"
        for kind, payload in [("register", {"factory": "KL-01", "type": "wall_panel"}), ("hotspot", {"score": 95}),
                              ("contamination", {"rejected": True, "confidence": 48}),
                              ("disposition", {"decision": "REUSE", "reason": "condition 0.82"}), ("certificate", {"cert": i})]:
            t0 = time.perf_counter(); db.write(kind, cid, payload); lat[kind].append((time.perf_counter() - t0) * 1000)
    for i in range(N * 10):
        t0 = time.perf_counter(); db.read(f"DB-{i % N}"); lat["query"].append((time.perf_counter() - t0) * 1000)
    return {k: summarize(v) for k, v in lat.items()}


def tamper_tests(make):
    out = []
    # T1 outsider edit
    db = make(); workload_small(db)
    db.c.execute("UPDATE rec SET payload=? WHERE component='DB-3' AND kind='disposition'", (json.dumps({"decision": "DISPOSE", "reason": "x"}),))
    ok, why = db.audit(); out.append({"case": "T1 outsider edits a disposition (no operator key)", "detected_by_fresh_auditor": not ok, "audit": why})
    # T2 insider edit without re-signing
    db = make(); workload_small(db)
    db.c.execute("UPDATE rec SET payload=? WHERE component='DB-3' AND kind='disposition'", (json.dumps({"decision": "REUSE", "reason": "edited"}),))
    ok, why = db.audit(); out.append({"case": "T2 insider edits a disposition, no re-signing", "detected_by_fresh_auditor": not ok, "audit": why})
    # T3 insider rewrite + re-sign
    db = make(); workload_small(db)
    db.c.execute("UPDATE rec SET payload=? WHERE component='DB-3' AND kind='disposition'", (json.dumps({"decision": "REUSE", "reason": "rewritten"}),))
    if hasattr(db, "rebuild"): db.rebuild()
    ok, why = db.audit(); out.append({"case": "T3 insider rewrites a past disposition and re-signs the chain", "detected_by_fresh_auditor": not ok, "audit": why})
    # T4 insider deletion + rebuild
    db = make(); workload_small(db)
    db.c.execute("DELETE FROM rec WHERE component='DB-5' AND kind='contamination'")
    if hasattr(db, "rebuild"): db.rebuild()
    ok, why = db.audit(); out.append({"case": "T4 insider deletes a batch rejection and rebuilds the chain", "detected_by_fresh_auditor": not ok, "audit": why})
    return out


def workload_small(db):
    for i in range(10):
        for kind, payload in [("register", {"t": 1}), ("contamination", {"rejected": True}), ("disposition", {"decision": "DISPOSE", "reason": "orig"})]:
            db.write(kind, f"DB-{i}", payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("n", nargs="?", type=int, default=100, help="operations per type (default 100)")
    ap.add_argument("--out", default="db_baseline_results.json", help="output JSON path (default db_baseline_results.json in the current folder)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--dbdir", default=tempfile.gettempdir(), help="folder for the scratch SQLite files (default: the system temporary folder, /tmp on Linux)")
    a = ap.parse_args(); N = a.n
    # refuse to replace an existing results file unless --force is given
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"ERROR: {os.path.abspath(a.out)} already exists; refusing to overwrite (use --force, or --out for a new path)")
    res = {"n_per_operation": N, "sqlite_version": sqlite3.sqlite_version, "durability": "WAL, synchronous=FULL"}
    os.makedirs(a.dbdir, exist_ok=True)
    dbpath = lambda name: os.path.join(a.dbdir, name)
    res["B1_plain_table"] = {"latency": workload(PlainDB(dbpath("b1.db"))), "tamper": tamper_tests(lambda: PlainDB(dbpath("b1t.db")))}
    res["B2_hash_chained_signed_log"] = {"latency": workload(ChainedDB(dbpath("b2.db"))), "tamper": tamper_tests(lambda: ChainedDB(dbpath("b2t.db")))}
    if os.path.dirname(a.out): os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    for k in ["B1_plain_table", "B2_hash_chained_signed_log"]:
        print(k, {op: v["median_ms"] for op, v in res[k]["latency"].items()})
        for t in res[k]["tamper"]: print("   ", t["case"], "->", "DETECTED" if t["detected_by_fresh_auditor"] else "NOT detected", "|", t["audit"])
