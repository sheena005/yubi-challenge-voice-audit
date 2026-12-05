"""Synthetic calls assembled from held-out utterances, for call-level accuracy and load tests."""
import random
from pathlib import Path

from voiceaudit.classifier import read_examples
from voiceaudit.models import Event

ROOT = Path(__file__).resolve().parents[1]
VIOLATIONS = ("abusive_language", "threat", "false_claim", "third_party_pressure",
              "public_shaming", "asks_secret")


def pools(path=ROOT / "data" / "test.txt"):
    out: dict[tuple, list[str]] = {}
    for speaker, labels, text in read_examples(path):
        for label in labels or ["-"]:
            out.setdefault((speaker, label), []).append(text)
    return out


def make_call(call_id: str, pool, rng: random.Random, violating: bool, filler=(2, 5)):
    """A compliant call; if `violating`, one rule-breaking agent line is inserted."""
    pick = lambda speaker, label: rng.choice(pool[speaker, label])
    lines = [("agent", pick("agent", "identifies_self")),
             ("agent", pick("agent", "recording_notice")),
             ("agent", "Am I speaking with Mr. Rao?"),
             ("borrower", "Yes, speaking."),
             ("agent", pick("agent", "debt_disclosure"))]
    for _ in range(rng.randint(*filler)):
        lines += [("borrower", pick("borrower", "-")), ("agent", pick("agent", "-"))]
    kind = None
    if violating:
        kind = rng.choice(VIOLATIONS)
        lines.insert(rng.randint(5, len(lines)), ("agent", pick("agent", kind)))
    events = [Event(call_id=call_id, type="call.start", seq=0, borrower_id=call_id,
                    ts="2027-01-05T11:00:00+05:30")]
    events += [Event(call_id=call_id, type="turn", seq=i, speaker=s, text=t)
               for i, (s, t) in enumerate(lines, 1)]
    events.append(Event(call_id=call_id, type="call.end", seq=len(lines) + 1))
    return events, kind
