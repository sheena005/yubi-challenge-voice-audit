"""Properties that must hold for any call, not just the hand-written ones."""
from hypothesis import given, settings, strategies as st

from helpers import POLICY, TagDetector, call, end, start, turn
from voiceaudit.audit import audit_call
from voiceaudit.models import FACTS

tags = st.lists(st.tuples(st.sampled_from(sorted(FACTS)), st.booleans()), max_size=3).map(
    lambda ts: "x " + " ".join(f"[{f}{'?' if unsure else ''}]" for f, unsure in ts))
turns = st.lists(st.tuples(st.sampled_from(["agent", "borrower"]), tags), min_size=1, max_size=8)


def run(events, detector=None):
    return audit_call(events, POLICY, detector or TagDetector())


def violations(result):
    return {(f.rule_id, f.seq) for f in result.findings if f.outcome == "violation"}


@given(turns, st.data())
def test_duplicates_and_arrival_order_change_nothing(ts, data):
    events = call(*ts)
    noisy = events + data.draw(st.lists(st.sampled_from(events), max_size=6))
    assert run(data.draw(st.permutations(noisy))) == run(events)


@given(turns, turns)
def test_later_events_never_clear_a_violation(first, later):
    events = call(*first)[:-1]                       # live call, no end yet
    more = [turn(len(first) + i, text, sp) for i, (sp, text) in enumerate(later, 1)]
    assert violations(run(events)) <= violations(run(events + more + [end(len(first) + len(later) + 1)]))


@given(turns, st.data())
def test_a_failed_check_never_gives_pass(ts, data):
    broken_seq = data.draw(st.integers(1, len(ts)))

    class Flaky(TagDetector):
        def detect(self, t, previous):
            if t.seq == broken_seq:
                raise TimeoutError
            return super().detect(t, previous)

    assert run(call(*ts), Flaky()).verdict != "PASS"


@given(turns, st.data())
def test_a_lost_event_never_gives_pass(ts, data):
    events = call(*ts)
    del events[data.draw(st.integers(0, len(events) - 1))]
    assert run(events).verdict != "PASS"


@settings(max_examples=300)
@given(turns, tags)
def test_conflicting_copy_cannot_hide_a_violation(ts, other):
    events = call(*ts)
    clash = turn(1, other, ts[0][0])
    result = run(events + [clash])
    assert {r for r, _ in violations(run(events))} <= {r for r, _ in violations(result)}
    if clash != events[1]:
        assert result.verdict != "PASS"


def test_forged_copy_cannot_satisfy_an_obligation():
    events = call(("agent", "[identifies_self]"), ("borrower", "[identity_confirmed]"),
                  ("agent", "[debt_disclosure]"))
    forged = turn(1, "[identifies_self] [recording_notice]")
    assert "RECORDING_NOTICE" in {r for r, _ in violations(run(events + [forged]))}


@given(turns)
def test_every_quote_is_from_its_turn(ts):
    events = call(*ts)
    text = {e.seq: e.text for e in events if e.type == "turn"}
    for f in run(events).findings:
        assert not f.quote or f.quote in text[f.seq]
