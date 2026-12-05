"""Turn a bag of events (any order, with duplicates) into a verdict."""
import re
from collections import Counter
from typing import Iterable, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .engine import Policy, evaluate
from .llm import INJECTION, LLMError
from .models import Event, Hit, Result

MIN_ASR_CONFIDENCE = 0.5
# Indic scripts. Detectors only read Latin-script English and Hinglish.
UNSUPPORTED_SCRIPT = re.compile(r"[\u0900-\u0DFF\u0600-\u06FF\u4E00-\u9FFF]")


class Detector(Protocol):
    def detect(self, turn: Event, previous: Event | None, policy: Policy | None = None) -> list[Hit]: ...


def canonical(event: Event) -> str:
    return event.model_dump_json()


def _detect_all(ordered: list[Event], policy: Policy, detector: Detector, issues: set[str]) -> list[Hit]:
    """Run the detector turn by turn.

    When copies of one seq disagree, a fact that breaks a rule counts if any copy has it,
    but a fact that satisfies an obligation counts only if every copy has it.
    """
    # A fact that any rule also treats as a breach or trigger keeps the strict reading.
    satisfiers = policy.obligations - {f for r in policy.rules
                                       for f in (r.facts[1:] if r.type == "require_before" else r.facts)}
    by_seq: dict[int, list[Event]] = {}
    for e in ordered:
        by_seq.setdefault(e.seq, []).append(e)

    hits: list[Hit] = []
    previous: list[Event | None] = [None]
    for seq in sorted(by_seq):
        runs: list[list[Hit]] = []
        for event in by_seq[seq]:
            if event.type != "turn":
                runs.append([])
                continue
            for before in previous:
                try:
                    runs.append(detector.detect(event, before, policy))
                except LLMError as exc:  # unchecked, so never PASS
                    issues.add("llm_unavailable")
                    runs.append(exc.hits)
                except Exception as exc:  # a failed check must never turn into PASS
                    issues.add(f"detector_error:{type(exc).__name__}")
                    runs.append([])
        agreed = set.intersection(*({h.fact for h in run} for run in runs)) if runs else set()
        hits += {h for run in runs for h in run if h.fact not in satisfiers or h.fact in agreed}
        previous = [e for e in by_seq[seq] if e.type == "turn"] or previous
    return hits


def audit_call(events: Iterable[Event], policy: Policy, detector: Detector,
               prior_calls_today: int = 0, investigator=None) -> Result:
    # Exact duplicates collapse; the sort makes the result independent of arrival order.
    unique = {canonical(e): e for e in events}
    ordered = [unique[k] for k in sorted(unique, key=lambda k: (unique[k].seq, k))]
    if not ordered:
        raise ValueError("no events")
    call_ids = {e.call_id for e in ordered}
    if len(call_ids) != 1:
        raise ValueError("events from more than one call")

    issues: set[str] = set()
    incomplete: set[str] = set()

    # Two different events with one seq: keep both, so neither can hide the other.
    if any(n > 1 for n in Counter(e.seq for e in ordered).values()):
        issues.add("conflicting_events")

    starts = [e for e in ordered if e.type == "call.start"]
    ends = [e for e in ordered if e.type == "call.end"]
    if not starts:
        incomplete.add("missing_call_start")
    if not ends:
        incomplete.add("missing_call_end")
    elif ordered[-1].seq > ends[0].seq:
        issues.add("event_after_call_end")

    seen = {e.seq for e in ordered}
    gaps = set(range(max(seen) + 1)) - seen
    if gaps:
        incomplete.add("sequence_gap")

    good_starts = []
    for s in starts:
        try:
            ZoneInfo(s.borrower_timezone)
            good_starts.append(s)
        except (ZoneInfoNotFoundError, ValueError):
            issues.add("unknown_timezone")

    turns = [e for e in ordered if e.type == "turn"]
    if not turns:
        incomplete.add("no_turns")
    for turn in turns:
        if turn.speaker == "unknown":
            issues.add("unknown_speaker")
        if turn.asr_confidence is not None and turn.asr_confidence < MIN_ASR_CONFIDENCE:
            issues.add("low_asr_confidence")
        if UNSUPPORTED_SCRIPT.search(turn.text):
            issues.add("unsupported_language")
    hits = _detect_all(ordered, policy, detector, issues)
    # A rule nothing can check (LLM-only behaviour, no LLM) must never lead to PASS.
    if getattr(detector, "judge", None) is None:
        issues |= {f"unchecked_rule:{r.id}" for r in policy.rules if any(map(policy.llm_only, r.facts))}
    if any(e.type == "turn" and INJECTION.search(e.text) for e in ordered):
        issues.add("instructions_to_auditor_in_transcript")

    def decide() -> tuple[list, str]:
        findings = evaluate(policy, good_starts, [e for e in ordered if e.type != "call.start"],
                            hits, gaps, prior_calls_today)
        if any(f.outcome == "violation" for f in findings):
            return findings, "VIOLATION"
        if incomplete:
            return findings, "INCOMPLETE"
        return findings, "REVIEW" if findings or issues else "PASS"

    findings, verdict = decide()
    trace: tuple[dict, ...] = ()
    # Only a complete call with sound data is investigated: no model can repair missing evidence.
    if investigator is not None and verdict == "REVIEW" and not issues:
        hits, trace = investigator.investigate(policy, turns, findings, hits)
        findings, verdict = decide()

    return Result(call_ids.pop(), verdict, tuple(findings), tuple(sorted(issues | incomplete)),
                  starts[0].agent_version if starts else "unknown",
                  tuple(sorted(hits, key=lambda h: (h.seq, h.fact, h.detector, h.quote, h.certain))),
                  trace)
