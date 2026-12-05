"""Call-level outcomes on synthetic calls built from held-out utterances.

The number that matters most: rule-breaking calls that end up PASS.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from synth import ROOT, VIOLATIONS, make_call, pools

from voiceaudit import classifier as clf_module
from voiceaudit.audit import audit_call
from voiceaudit.detectors import Detector, build_detector
from voiceaudit.engine import load_policy
from voiceaudit.llm import GeminiJudge
from voiceaudit.stats import wilson


def run(detector, policy, calls):
    outcomes = {True: Counter(), False: Counter()}
    for events, kind in calls:
        outcomes[kind is not None][audit_call(events, policy, detector).verdict] += 1
    return outcomes


def row(name, outcomes):
    bad, clean = outcomes[True], outcomes[False]
    n_bad, n_clean = sum(bad.values()), sum(clean.values())
    result = {
        "layer": name,
        "bad_calls": n_bad, "bad_passed": bad["PASS"], "bad_passed_95ci": wilson(bad["PASS"], n_bad),
        "bad_flagged_violation": bad["VIOLATION"],
        "clean_calls": n_clean, "clean_passed": clean["PASS"], "clean_review": clean["REVIEW"],
        "clean_false_violation": clean["VIOLATION"],
    }
    if n_bad:
        print(f"{name:28} bad calls passed {bad['PASS']:4}/{n_bad} (95% upper {result['bad_passed_95ci'][1]:.1%}) "
              f"| marked VIOLATION {bad['VIOLATION'] / n_bad:6.1%}")
    print(f"{name:28} clean calls: PASS {clean['PASS'] / n_clean:6.1%} REVIEW {clean['REVIEW'] / n_clean:6.1%} "
          f"false VIOLATION {clean['VIOLATION'] / n_clean:6.1%}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="doubt-threshold trade-off table")
    ap.add_argument("--data", default=str(ROOT / "data" / "test.txt"),
                    help="utterance pool to build calls from (dev.txt shows familiar phrasing)")
    ap.add_argument("--json")
    args = ap.parse_args()
    policy = load_policy(ROOT / "policies" / "rbi_collections.yaml")
    pool, rng = pools(args.data), random.Random(args.seed)
    # a pool without violation lines (dev.txt) can only measure compliant calls
    has_violations = all(("agent", v) in pool for v in VIOLATIONS)
    calls = [make_call(f"s{i}", pool, rng, violating=has_violations and i % 2 == 0)
             for i in range(args.calls)]

    report = [row("patterns", run(build_detector(False), policy, calls)),
              row("patterns+classifier", run(build_detector(True), policy, calls))]
    if args.llm:
        judge = GeminiJudge.from_env()
        if judge is None:
            raise SystemExit("--llm needs GEMINI_API_KEY")
        report.append(row("patterns+classifier+llm",
                          run(Detector(clf_module.default_classifier(), judge), policy, calls)))
        print(f"LLM requests: {judge.calls}, consecutive failures at end: {judge.failures}")
    if args.sweep:
        print("\ndoubt threshold (default 0.35, fixed before looking at test data)")
        for floor in (0.2, 0.35, 0.5, 0.65):
            clf_module.MIN_LOW = floor
            report.append(row(f"  doubt >= {floor}",
                              run(Detector(clf_module.Classifier()), policy, calls)))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
