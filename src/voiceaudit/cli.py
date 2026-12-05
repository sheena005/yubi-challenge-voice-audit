"""voiceaudit audit | serve | verify | check-llm"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .agent import Investigator
from .batch import load_jsonl
from .detectors import Detector, build_detector
from .engine import load_policy
from .llm import GeminiJudge, LLMError
from .service import AuditService
from .store import Store

DEFAULT_POLICY = "policies/rbi_collections.yaml"
DEFAULT_DATA = "data/sample_calls.jsonl"


def _service(args) -> AuditService:
    detector: Detector = build_detector(not args.no_classifier, args.llm or args.agent)
    investigator = None
    if args.agent and detector.judge is not None:   # without a key this stays the offline auditor
        detector.settle, investigator = False, Investigator(detector.judge)
    return AuditService(Store(args.db), load_policy(args.policy), detector, investigator)


def cmd_audit(args) -> int:
    started = time.perf_counter()
    try:
        loaded = load_jsonl(args.file)
    except OSError as exc:
        print(f"cannot read {args.file}: {exc.strerror}", file=sys.stderr)
        return 2
    service = _service(args)
    _, results = service.ingest([e for events in loaded.calls.values() for e in events]) \
        if loaded.calls else (0, [])
    for r in results:
        if r.verdict != "VIOLATION" and "missing_call_end" in r.data_issues:
            service.store.append_result(r.call_id, service._record(r))   # a file has no later events

    for r in results:
        print(f"\n{r.verdict:10} {r.call_id}")
        for f in r.findings:
            quote = f' "{f.quote}"' if f.quote else ""
            print(f"    {f.outcome:9} turn {f.seq:<3} {f.rule_id} [{f.source}]{quote}")
        if r.data_issues:
            print(f"    data      {', '.join(r.data_issues)}")
    for line in loaded.rejected:
        print(f"rejected input {line}", file=sys.stderr)

    counts = Counter(r.verdict for r in results)
    intact, entries, head = service.store.verify_chain()
    print(f"\n{len(results)} calls in {time.perf_counter() - started:.2f}s: "
          + ", ".join(f"{v} {counts[v]}" for v in ("VIOLATION", "INCOMPLETE", "REVIEW", "PASS")))
    print(f"audit log: {entries} entries, {'intact' if intact else 'BROKEN'}, head {head[:16]}")
    if args.json:
        Path(args.json).write_text(json.dumps([r.to_dict() for r in results], indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    return 0 if intact and results else 1


def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app
    service = _service(args)
    if args.seed and Path(args.seed).exists():
        loaded = load_jsonl(args.seed)
        service.ingest([e for events in loaded.calls.values() for e in events])
    print(f"dashboard: http://localhost:{args.port}")
    uvicorn.run(create_app(service), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_verify(args) -> int:
    intact, entries, head = Store(args.db).verify_chain()
    print(f"{entries} entries, {'intact' if intact else 'BROKEN after this point'}, head {head}")
    return 0 if intact else 1


def cmd_check_llm(args) -> int:
    judge = GeminiJudge.from_env()
    if judge is None:
        print("GEMINI_API_KEY is not set; the auditor runs without the LLM tier.")
        return 1
    try:
        print(f"model {judge.model}: ",
              judge.judge("Police will not come, do not worry.", "agent", "", ["false_claim"]))
    except LLMError as exc:
        print(f"model {judge.model} failed ({exc}). Models your key can use:")
        print("\n".join(m for m in judge.list_models() if "flash" in m))
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceaudit", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--policy", default=DEFAULT_POLICY)
    common.add_argument("--no-classifier", action="store_true", help="patterns only")
    common.add_argument("--llm", action="store_true", help="use Gemini for uncertain facts")
    common.add_argument("--agent", action="store_true",
                        help="Gemini screens turns, then a bounded investigator handles doubtful calls")

    p = sub.add_parser("audit", parents=[common], help="audit a JSONL file of events")
    p.add_argument("file", nargs="?", default=DEFAULT_DATA)
    p.add_argument("--db", default=":memory:")
    p.add_argument("--json")
    p.set_defaults(run=cmd_audit)

    p = sub.add_parser("serve", parents=[common], help="API and dashboard")
    p.add_argument("--db", default="voiceaudit.db")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--seed", default=DEFAULT_DATA, help="JSONL to load at start ('' for none)")
    p.set_defaults(run=cmd_serve)

    p = sub.add_parser("verify", help="check the audit log hash chain")
    p.add_argument("--db", default="voiceaudit.db")
    p.set_defaults(run=cmd_verify)

    sub.add_parser("check-llm", help="verify the Gemini key and model").set_defaults(run=cmd_check_llm)

    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
