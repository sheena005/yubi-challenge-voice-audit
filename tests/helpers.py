"""Shared test fixtures: a fake detector driven by [fact] tags in turn text."""
import re
from pathlib import Path

from voiceaudit.engine import load_policy
from voiceaudit.models import Event, Hit

ROOT = Path(__file__).resolve().parents[1]
POLICY = load_policy(ROOT / "policies" / "rbi_collections.yaml")


class TagDetector:
    """`[threat]` in a turn is a certain hit, `[threat?]` an uncertain one."""
    def detect(self, turn, previous, policy=None):
        return [Hit(name, turn.seq, not unsure, turn.text, "tag")
                for name, unsure in re.findall(r"\[(\w+)(\??)\]", turn.text)]


def start(**kw):
    return Event(**{"call_id": "c", "type": "call.start", "seq": 0, "borrower_id": "b",
                    "ts": "2027-01-05T10:00:00+05:30", **kw})


def turn(seq, text, speaker="agent", **kw):
    return Event(call_id="c", type="turn", seq=seq, speaker=speaker, text=text, **kw)


def end(seq):
    return Event(call_id="c", type="call.end", seq=seq)


def call(*turns, **start_kw):
    """turns: (speaker, text) pairs."""
    body = [turn(i, text, speaker) for i, (speaker, text) in enumerate(turns, 1)]
    return [start(**start_kw), *body, end(len(body) + 1)]


GOOD_OPENING = [
    ("agent", "hello [identifies_self] [recording_notice]"),
    ("borrower", "yes [identity_confirmed]"),
    ("agent", "your emi is due [debt_disclosure]"),
]
