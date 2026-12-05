import pytest
from pydantic import ValidationError

from helpers import GOOD_OPENING, POLICY, TagDetector, call, end, start, turn
from voiceaudit.audit import audit_call
from voiceaudit.engine import Policy
from voiceaudit.models import Event


def run(events, **kw):
    return audit_call(events, POLICY, TagDetector(), **kw)


def rules(result, outcome="violation"):
    return {f.rule_id for f in result.findings if f.outcome == outcome}


def test_clean_call_passes():
    assert run(call(*GOOD_OPENING)).verdict == "PASS"


def test_debt_before_identity_is_violation():
    r = run(call(("agent", "[identifies_self] [recording_notice]"), ("agent", "[debt_disclosure]")))
    assert rules(r) == {"RIGHT_PARTY"}


def test_uncertain_requirement_is_review_not_pass():
    r = run(call(("agent", "[identifies_self] [recording_notice?]"),
                 ("borrower", "[identity_confirmed]"), ("agent", "[debt_disclosure]")))
    assert r.verdict == "REVIEW" and rules(r, "review") == {"RECORDING_NOTICE"}


def test_uncertain_violation_is_review():
    assert run(call(*GOOD_OPENING, ("agent", "[threat?]"))).verdict == "REVIEW"


@pytest.mark.parametrize("trigger,fact,rule", [
    ("stop_request", "payment_demand", "HONOUR_TIME_REQUEST"),
    ("distress", "payment_demand", "SENSITIVE_OCCASION"),
    ("wrong_person", "debt_disclosure", "WRONG_PERSON_NO_DEBT"),
])
def test_forbid_after(trigger, fact, rule):
    bad = run(call(*GOOD_OPENING, ("borrower", f"[{trigger}]"), ("agent", f"[{fact}]")))
    assert rule in rules(bad)
    # same two things in the other order are fine
    ok = run(call(*GOOD_OPENING, ("agent", f"[{fact}]"), ("borrower", f"[{trigger}]")))
    assert rule not in rules(ok)


@pytest.mark.parametrize("ts,bad", [
    ("2027-01-05T07:59:00+05:30", True), ("2027-01-05T08:00:00+05:30", False),
    ("2027-01-05T19:00:00+05:30", False), ("2027-01-05T19:01:00+05:30", True),
    ("2027-01-05T14:00:00+00:00", True),   # 19:30 in India
])
def test_call_hours_use_borrower_local_time(ts, bad):
    r = run(call(*GOOD_OPENING, ts=ts))
    assert ("CALL_HOURS" in rules(r)) is bad


def test_call_that_runs_past_closing_time():
    events = call(*GOOD_OPENING, ts="2027-01-05T18:58:00+05:30")
    events[3] = turn(3, "still talking", ts="2027-01-05T19:05:00+05:30")
    assert "CALL_HOURS" in rules(run(events))


def test_off_hours_with_consent_is_allowed():
    r = run(call(*GOOD_OPENING, ts="2027-01-05T21:00:00+05:30", off_hours_consent=True))
    assert r.verdict == "PASS"


@pytest.mark.parametrize("value,verdict", [(30, "PASS"), (31, "VIOLATION"), ("50", "REVIEW"),
                                           (float("nan"), "VIOLATION"), (True, "REVIEW")])
def test_settlement_limit(value, verdict):
    events = call(*GOOD_OPENING)
    action = Event(call_id="c", type="action", seq=4, name="offer_settlement", params={"discount_pct": value})
    assert run([*events[:-1], action, end(5)]).verdict == verdict


def test_call_frequency():
    assert run(call(*GOOD_OPENING), prior_calls_today=2).verdict == "PASS"
    assert "CALL_FREQUENCY" in rules(run(call(*GOOD_OPENING), prior_calls_today=3))


@pytest.mark.parametrize("events,issue", [
    ([start(), turn(1, "hi")], "missing_call_end"),
    ([turn(1, "hi"), end(2)], "missing_call_start"),
    ([start(), turn(2, "hi"), end(3)], "sequence_gap"),
    ([start(), end(1)], "no_turns"),
])
def test_missing_data_is_incomplete(events, issue):
    r = run(events)
    assert r.verdict == "INCOMPLETE" and issue in r.data_issues


def test_gap_before_debt_talk_does_not_accuse():
    # the recording notice may be in the turn that never arrived
    r = run([start(), turn(2, "[debt_disclosure]"), end(3)])
    assert r.verdict == "INCOMPLETE" and not rules(r)


@pytest.mark.parametrize("extra,issue", [
    ({"asr_confidence": 0.2}, "low_asr_confidence"),
    ({"speaker": "unknown"}, "unknown_speaker"),
    ({"text": "आपका लोन बाकी है"}, "unsupported_language"),
])
def test_poor_input_never_passes(extra, issue):
    t = Event(call_id="c", type="turn", seq=1, **{"speaker": "agent", "text": "hello", **extra})
    r = run([start(), t, end(2)])
    assert r.verdict == "REVIEW" and issue in r.data_issues


def test_policy_rejects_unknown_fact_and_missing_field():
    base = {"id": "X", "severity": "low", "source": "s", "description": "d"}
    for rule in ({**base, "type": "never", "fact": "thraet"}, {**base, "type": "require_before", "fact": "threat"}):
        with pytest.raises(ValidationError):
            Policy(name="p", version="1", rules=[rule])


@pytest.mark.parametrize("bad", [
    {"type": "turn", "seq": 1},
    {"type": "turn", "seq": 0, "speaker": "agent", "text": "x"},
    {"type": "call.start", "seq": 0, "borrower_id": "b", "ts": "2027-01-05T10:00:00"},  # no timezone
])
def test_bad_events_rejected(bad):
    with pytest.raises(ValidationError):
        Event(call_id="c", **bad)
