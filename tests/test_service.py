import codecs
import json

import pytest
from fastapi.testclient import TestClient

from helpers import GOOD_OPENING, POLICY, TagDetector, call, end, start, turn
from voiceaudit.api import create_app
from voiceaudit.batch import load_jsonl
from voiceaudit.service import AuditService, in_review_sample
from voiceaudit.stats import cusum_alarm, wilson
from voiceaudit.store import Store


def service(path=":memory:"):
    return AuditService(Store(path), POLICY, TagDetector())


def payload(events):
    return {"events": [e.model_dump(mode="json", exclude_defaults=True) for e in events]}


def test_replaying_a_call_adds_nothing():
    s = service()
    events = call(*GOOD_OPENING)
    assert s.ingest(events)[0] == len(events)
    assert s.ingest(events)[0] == 0 and s.ingest(events[::-1])[0] == 0
    assert s.store.verify_chain()[:2] == (True, 1)       # one audit, not three


def test_accepted_events_survive_restart(tmp_path):
    db = str(tmp_path / "a.db")
    first = service(db)
    first.ingest(call(*GOOD_OPENING)[:2])
    first.store.db.close()
    assert len(service(db).store.events("c")) == 2


@pytest.mark.parametrize("sql", [
    "UPDATE audit_log SET result = replace(result, 'VIOLATION', 'PASS') WHERE id = 1",
    "DELETE FROM audit_log WHERE id = 1",
    "UPDATE audit_log SET call_id = 'other' WHERE id = 1",
])
def test_tampering_breaks_the_chain(sql):
    s = service()
    for name in ("a", "b"):
        s.ingest([e.model_copy(update={"call_id": name}) for e in call(("agent", "[threat]"))])
    assert s.store.verify_chain()[0]
    s.store.db.execute(sql)
    assert not s.store.verify_chain()[0]


def test_call_frequency_counts_stored_calls_in_any_arrival_order():
    s = service()
    calls = [[e.model_copy(update={"call_id": f"c{i}"}) for e in
              call(*GOOD_OPENING, ts=f"2027-01-05T1{i}:00:00+05:30")] for i in range(4)]
    for events in reversed(calls):
        s.ingest(events)
    assert [s.audit(f"c{i}").verdict for i in range(4)] == ["PASS", "PASS", "PASS", "VIOLATION"]


def test_api_live_flow_and_idempotency():
    client = TestClient(create_app(service()))
    live = [start(), turn(1, "[threat]")]
    first = client.post("/api/events", json=payload(live)).json()
    assert first["accepted"] == 2 and first["results"][0]["verdict"] == "VIOLATION"
    assert client.post("/api/events", json=payload(live)).json()["duplicates"] == 2
    client.post("/api/events", json=payload([end(2)]))
    assert client.get("/api/calls").json()[0]["verdict"] == "VIOLATION"
    assert client.get("/api/summary").json()["violations_by_rule"] == {"NO_THREAT": 1}
    assert client.get("/api/log/verify").json()["intact"]
    assert client.get("/api/calls/nope").status_code == 404
    assert client.post("/api/events", json={"events": [{"type": "turn"}]}).status_code == 422
    assert client.get("/").status_code == 200


def test_token_protects_writes(monkeypatch):
    monkeypatch.setenv("VOICEAUDIT_TOKEN", "s3cret")
    client = TestClient(create_app(service()))
    body = payload(call(*GOOD_OPENING))
    assert client.post("/api/events", json=body).status_code == 401
    assert client.post("/api/events", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_miss_rate_comes_from_labelled_pass_calls():
    s = service()
    sampled = [f"k{i}" for i in range(2000) if in_review_sample(f"k{i}")][:10]
    for name in sampled:
        s.ingest([e.model_copy(update={"call_id": name, "borrower_id": name}) for e in call(*GOOD_OPENING)])
    assert s.summary()["pass_sample"]["miss_rate_95ci"] is None
    for i, name in enumerate(sampled):
        s.store.set_label(name, i == 0)
    sample = s.summary()["pass_sample"]
    assert (sample["checked"], sample["missed"]) == (10, 1) and sample["miss_rate_95ci"][1] > 0.1


def test_statistics():
    low, high = wilson(0, 100)
    assert low == 0 and 0.03 < high < 0.04
    assert cusum_alarm([False] * 200, 0.05, 0.2) is None
    assert 100 <= cusum_alarm([False] * 100 + [True] * 50, 0.05, 0.2) < 110


def nested(depth):
    value = 1
    for _ in range(depth):
        value = {"a": value}
    return value


def test_hostile_lines_are_rejected_not_fatal(tmp_path):
    first, last = (json.dumps(e).encode() for e in payload([start(), end(1)])["events"])
    deep_action = {"call_id": "c", "type": "action", "seq": 1, "name": "x", "params": nested(900)}
    path = tmp_path / "calls.jsonl"
    path.write_bytes(b"\n".join([
        codecs.BOM_UTF8 + first,                # what a Windows editor writes
        b"\xff\xfe not utf-8",
        b'{"a":' * 100_000 + b"1" + b"}" * 100_000,
        json.dumps(deep_action).encode(),
        last,
    ]))
    loaded = load_jsonl(path)
    assert [e.type for e in loaded.calls["c"]] == ["call.start", "call.end"]
    assert [line.split(":")[0] for line in loaded.rejected] == ["line 2", "line 3", "line 4"]


@pytest.mark.parametrize("bad", [
    {"call_id": "c", "type": "turn", "seq": 1, "speaker": "agent", "text": chr(0xD800) + " pay"},
    {"call_id": "c", "type": "action", "seq": 1, "name": "x", "params": nested(900)},
])
def test_api_refuses_unstorable_events_without_failing(bad):
    s = service()
    client = TestClient(create_app(s), raise_server_exceptions=False)
    reply = client.post("/api/events", content=json.dumps({"events": [bad]}),
                        headers={"Content-Type": "application/json"})
    assert reply.status_code == 422 and "input" not in reply.json()["detail"][0]
    assert s.store.events("c") == []
