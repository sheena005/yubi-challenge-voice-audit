"""Throughput and latency of the offline auditor on synthetic calls.

    python scripts/benchmark.py --calls 5000 --workers 4
"""
import argparse
import os
import platform
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from synth import ROOT, make_call, pools

from voiceaudit.audit import audit_call
from voiceaudit.detectors import build_detector
from voiceaudit.engine import load_policy
from voiceaudit.service import AuditService
from voiceaudit.store import Store

POLICY = ROOT / "policies" / "rbi_collections.yaml"


def build(n, seed):
    pool, rng = pools(), random.Random(seed)
    calls = []
    for i in range(n):
        events, _ = make_call(f"b{seed}-{i}", pool, rng, violating=rng.random() < 0.1, filler=(3, 10))
        # unique digits per turn, so no layer can benefit from repeated text
        calls.append([e.model_copy(update={"text": f"{e.text} {rng.randint(0, 10**6)}"})
                      if e.type == "turn" else e for e in events])
    return calls


def work(job):
    n, seed = job
    policy, detector = load_policy(POLICY), build_detector()
    calls = build(n, seed)
    latencies = []
    started = time.perf_counter()
    for events in calls:
        t = time.perf_counter()
        audit_call(events, policy, detector)
        latencies.append((time.perf_counter() - t) * 1000)
    return time.perf_counter() - started, latencies, sum(len(c) - 2 for c in calls)


def pct(values, q):
    return sorted(values)[min(len(values) - 1, int(q * len(values)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--stored", type=int, default=500, help="calls for the durable-storage run")
    args = ap.parse_args()
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, {os.cpu_count()} CPUs")

    elapsed, latencies, turns = work((args.calls, 1))
    rate = args.calls / elapsed
    print(f"\naudit only, 1 process: {args.calls} calls, {turns} turns ({turns / args.calls:.1f}/call)")
    print(f"  {rate:.0f} calls/s, {turns / elapsed:.0f} turns/s")
    print(f"  per call p50 {pct(latencies, .5):.1f} ms, p95 {pct(latencies, .95):.1f} ms, "
          f"p99 {pct(latencies, .99):.1f} ms")
    print(f"  100,000 calls take {100_000 / rate / 60:.1f} min; daily average load is 1.16 calls/s")

    if args.workers > 1:
        jobs = [(args.calls, 100 + i) for i in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(work, jobs))
        parallel = sum(args.calls / e for e, _, _ in done)
        print(f"\n{args.workers} processes (calls partitioned, no shared state): {parallel:.0f} calls/s, "
              f"{parallel / rate:.1f}x one process")

    with tempfile.TemporaryDirectory() as tmp:
        service = AuditService(Store(str(Path(tmp) / "bench.db")), load_policy(POLICY), build_detector())
        calls = build(args.stored, 999)
        started = time.perf_counter()
        for events in calls:
            service.ingest(events)
        elapsed = time.perf_counter() - started
        print(f"\ndurable ingest + audit + hash chain (SQLite, fsync): {args.stored / elapsed:.0f} calls/s")
        service.store.db.close()


if __name__ == "__main__":
    main()
