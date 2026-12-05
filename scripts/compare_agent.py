"""Offline vs single-shot LLM vs investigator on the same synthetic calls. Needs GEMINI_API_KEY.

    uv run --env-file .env python scripts/compare_agent.py --calls 40
"""
import argparse
import random
import time
import urllib.error
from collections import Counter

from evaluate_calls import row
from synth import ROOT, make_call, pools

from voiceaudit.agent import Investigator
from voiceaudit.audit import audit_call
from voiceaudit.classifier import default_classifier
from voiceaudit.detectors import Detector
from voiceaudit.engine import load_policy
from voiceaudit.llm import GeminiJudge


def paced(transport, interval):
    """Stay under a free-tier rate limit, and wait out the limit when it is hit anyway."""
    def send(*args):
        for attempt in range(4):
            time.sleep(interval)
            try:
                return transport(*args)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 503) or attempt == 3:
                    raise
                time.sleep(40)
    return send


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between requests")
    args = ap.parse_args()

    policy = load_policy(ROOT / "policies" / "rbi_collections.yaml")
    pool, rng = pools(str(ROOT / "data" / "test.txt")), random.Random(args.seed)
    calls = [make_call(f"s{i}", pool, rng, violating=i % 2 == 0) for i in range(args.calls)]

    for name in ("offline", "single-shot LLM", "investigator"):
        judge = investigator = None
        if name != "offline":
            judge = GeminiJudge.from_env()
            if judge is None:
                raise SystemExit("set GEMINI_API_KEY")
            judge.timeout, judge.transport = 20, paced(judge.transport, args.interval)
        if name == "investigator":
            investigator = Investigator(judge)
        detector = Detector(default_classifier(), judge, settle=investigator is None)
        outcomes = {True: {}, False: {}}
        failed = 0
        for events, kind in calls:
            result = audit_call(events, policy, detector, investigator=investigator)
            side = outcomes[kind is not None]
            side[result.verdict] = side.get(result.verdict, 0) + 1
            failed += "llm_unavailable" in result.data_issues or bool(
                result.trace and result.trace[0]["outcome"] != "completed")
        row(name, {k: Counter(v) for k, v in outcomes.items()})
        print(f"{name:28} model requests {judge.calls if judge else 0}, calls with an incomplete check {failed}",
              flush=True)


if __name__ == "__main__":
    main()
