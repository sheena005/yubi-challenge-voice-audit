"""SQLite storage: idempotent events, and an append-only, hash-chained audit log.

Known limit: one SQLite file and one writer lock. Past one node, move events to a log
partitioned by call_id (Kafka or similar) and results to Postgres.
"""
import hashlib
import json
import sqlite3
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from .models import Event

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  call_id TEXT NOT NULL, seq INTEGER NOT NULL, digest TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (call_id, seq, digest));
CREATE TABLE IF NOT EXISTS starts(
  call_id TEXT NOT NULL, borrower_id TEXT NOT NULL, ts_utc TEXT NOT NULL,
  PRIMARY KEY (call_id, borrower_id, ts_utc));
CREATE INDEX IF NOT EXISTS starts_borrower ON starts(borrower_id, ts_utc);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT NOT NULL, result TEXT NOT NULL,
  prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS audit_call ON audit_log(call_id, id);
CREATE TABLE IF NOT EXISTS labels(call_id TEXT PRIMARY KEY, violation INTEGER NOT NULL);
"""
GENESIS = "0" * 64


def _stamp(ts: datetime) -> str:
    return f"{ts.timestamp():017.3f}"   # fixed width, so text order is time order


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")   # accepted means on disk
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    def _write(self, work):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                result = work()
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")
            return result

    def add_events(self, events: list[Event]) -> int:
        """Store events atomically; returns how many were new."""
        def work():
            new = 0
            for e in events:
                body = e.model_dump_json()
                cursor = self.db.execute("INSERT OR IGNORE INTO events VALUES (?,?,?,?)",
                                         (e.call_id, e.seq, _sha(body), body))
                new += cursor.rowcount
                if e.type == "call.start":
                    self.db.execute("INSERT OR IGNORE INTO starts VALUES (?,?,?)",
                                    (e.call_id, e.borrower_id, _stamp(e.ts)))
            return new
        return self._write(work)

    def events(self, call_id: str) -> list[Event]:
        with self.lock:
            rows = self.db.execute("SELECT body FROM events WHERE call_id=? ORDER BY seq, body",
                                   (call_id,)).fetchall()
        return [Event.model_validate_json(r[0]) for r in rows]

    def prior_calls_today(self, call_id: str, events: list[Event]) -> int:
        starts = sorted((e for e in events if e.type == "call.start"), key=lambda e: e.ts)
        if not starts:
            return 0
        s = starts[0]
        try:
            zone = ZoneInfo(s.borrower_timezone)
        except (KeyError, ValueError):
            return 0
        local = s.ts.astimezone(zone)
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        low, here = _stamp(midnight), _stamp(local)
        # calls earlier that local day, with call_id breaking ties on identical timestamps
        with self.lock:
            row = self.db.execute(
                "SELECT COUNT(DISTINCT call_id) FROM starts WHERE borrower_id=? AND call_id<>? "
                "AND ts_utc>=? AND (ts_utc<? OR (ts_utc=? AND call_id<?))",
                (s.borrower_id, call_id, low, here, here, call_id)).fetchone()
        return row[0]

    def append_result(self, call_id: str, result: dict) -> bool:
        """Append to the chain unless it repeats the call's latest entry."""
        body = json.dumps(result, sort_keys=True, ensure_ascii=False)

        def work():
            last = self.db.execute("SELECT result FROM audit_log WHERE call_id=? ORDER BY id DESC LIMIT 1",
                                   (call_id,)).fetchone()
            if last and last[0] == body:
                return False
            head = self.db.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
            prev = head[0] if head else GENESIS
            self.db.execute("INSERT INTO audit_log(call_id,result,prev_hash,hash) VALUES (?,?,?,?)",
                            (call_id, body, prev, _sha(prev + call_id + "\n" + body)))
            return True
        return self._write(work)

    def latest_result(self, call_id: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT result FROM audit_log WHERE call_id=? ORDER BY id DESC LIMIT 1",
                                  (call_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def latest_results(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT result FROM audit_log WHERE id IN "
                                   "(SELECT MAX(id) FROM audit_log GROUP BY call_id) ORDER BY id").fetchall()
        return [json.loads(r[0]) for r in rows]

    def verify_chain(self) -> tuple[bool, int, str]:
        """(intact, entries checked, head hash). Keep the head hash elsewhere to catch truncation."""
        prev, count = GENESIS, 0
        with self.lock:
            for call_id, body, stored_prev, stored in self.db.execute(
                    "SELECT call_id,result,prev_hash,hash FROM audit_log ORDER BY id"):
                if stored_prev != prev or stored != _sha(prev + call_id + "\n" + body):
                    return False, count, prev
                prev, count = stored, count + 1
        return True, count, prev

    def set_label(self, call_id: str, violation: bool) -> None:
        self._write(lambda: self.db.execute("INSERT OR REPLACE INTO labels VALUES (?,?)",
                                            (call_id, int(violation))))

    def labels(self) -> dict[str, bool]:
        with self.lock:
            return {c: bool(v) for c, v in self.db.execute("SELECT call_id, violation FROM labels")}
