"""Behaviours defined in the policy, and drafting them from plain text."""
import json

import pytest
import yaml
from fastapi.testclient import TestClient

from helpers import POLICY, ROOT, call
from voiceaudit.api import create_app
from voiceaudit.audit import audit_call
from voiceaudit.detectors import Detector
from voiceaudit.draft import DraftError, build_draft, split_lines
from voiceaudit.engine import Policy, load_policy
from voiceaudit.llm import GeminiJudge
from voiceaudit.service import AuditService
from voiceaudit.store import Store

WAIVER = {"speaker": "agent", "meaning": "the agent promises to waive the loan", "phrases": ["waive", "maaf kar denge"]}
NO_WAIVER = {"id": "NO_WAIVER", "type": "never", "fact": "waiver", "severity": "high", "source": "t", "description": "d"}
OFFER = ("agent", "We will waive your loan.")
HELLO = ("agent", "Hello, good morning.")


def policy(rules=(NO_WAIVER,), **fact):
    return Policy.model_validate({"name": "t", "version": "1", "facts": {"waiver": {**WAIVER, **fact}},
                                  "rules": list(rules)})


def judge(yes_about="\0", seen=None):
    def transport(url, body, key, timeout):
        data = json.loads(body["contents"][0]["parts"][0]["text"])
        if seen is not None:
            seen.append(data)
        text = json.dumps({f: "yes" if yes_about in data["utterance"] else "no" for f in data["labels"]})
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return GeminiJudge("k", transport=transport)


def run(p, *turns, llm=None):
    return audit_call(call(*turns), p, Detector(judge=llm))


def test_phrase_makes_a_certain_violation_and_negation_only_a_doubt():
    assert run(policy(), OFFER).verdict == "VIOLATION"
    assert run(policy(), ("agent", "We cannot waive your loan.")).verdict == "REVIEW"
    assert run(policy(), ("agent", "Your waiver form.")).verdict == "PASS"      # whole words only
    assert run(policy(), ("borrower", "Please waive it.")).verdict == "PASS"    # other speaker


def test_behaviour_without_phrases_is_never_pass_and_never_accused_by_the_model():
    p = policy(phrases=[])
    keyless = run(p, HELLO)
    assert keyless.verdict == "REVIEW" and keyless.data_issues == ("unchecked_rule:NO_WAIVER",)
    seen = []
    assert run(p, ("agent", "Forget the money."), llm=judge("Forget", seen)).verdict == "REVIEW"
    assert seen[0]["labels"]["waiver"] == WAIVER["meaning"]
    assert run(p, HELLO, llm=judge()).verdict == "PASS"


def test_obligation_is_only_a_violation_when_phrases_define_it():
    rule = {**NO_WAIVER, "type": "require_before", "before": "debt_disclosure"}
    debt = ("agent", "Your EMI is overdue.")
    assert [f.outcome for f in run(policy([rule], phrases=[]), debt, llm=judge()).findings] == ["review"]
    assert run(policy([rule]), debt).verdict == "VIOLATION"
    assert run(policy([rule]), ("agent", "We can waive the late fee."), debt).verdict == "PASS"
    assert run(policy([rule]), ("agent", "We will not waive anything."), debt).verdict == "VIOLATION"


def test_an_added_rule_cannot_loosen_a_built_in_check():
    # a custom obligation on a breach fact must not switch on the "every copy agrees" filter for it
    odd = {**NO_WAIVER, "id": "X", "type": "require_before", "fact": "threat", "before": "debt_disclosure"}
    added = Policy.model_validate({**POLICY.model_dump(mode="json", exclude_none=True),
                                   "rules": [r.model_dump(mode="json", exclude_none=True) for r in POLICY.rules] + [odd]})
    events = call(("agent", "Pay today or we will send our boys to your house."))
    events.append(events[1].model_copy(update={"text": "Hello."}))   # conflicting copy of seq 1
    assert "NO_THREAT" in {f.rule_id for f in audit_call(events, added, Detector()).findings}


@pytest.mark.parametrize("change", [
    {"facts": {"threat": WAIVER}},
    {"facts": {"Bad Name": WAIVER}},
    {"facts": {}},
    {"facts": {"waiver": {**WAIVER, "regex": "(a+)+$"}}},
    {"facts": {"waiver": {**WAIVER, "phrases": ["x" * 500]}}},
])
def test_bad_policy_is_rejected(change):
    with pytest.raises(ValueError):
        Policy.model_validate({"name": "t", "version": "1", "rules": [NO_WAIVER], **change})


REPLY = {
    "facts": [{"name": "waiver", **WAIVER, "phrases": ["maafi", "waive your loan"]}],
    "rules": [{"line": 1, "type": "never", "severity": "high", "fact": "waiver"},
              {"line": 2, "type": "time_window", "severity": "high", "start": "08:00", "end": "18:00"},
              {"line": 3, "type": "never", "severity": "low", "fact": "made_up"},
              {"line": 4, "type": "action_limit", "severity": "low", "action": "gift", "param": "n", "max": 1}],
    "unsupported": [{"line": 5, "reason": "tone cannot be checked"}],
}
TEXT = ("- Never promise a waiver.\n- No calls after 6 pm.\n- Be nice to made up things.\n"
        "- One gift only.\n- Sound friendly.\n- Forgotten line.")


def client():
    def transport(*a):
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(REPLY)}]}}]}
    service = AuditService(Store(), POLICY, Detector(judge=GeminiJudge("k", transport=transport)))
    return service, TestClient(create_app(service))


def test_draft_shows_every_line_and_changes_nothing_until_applied():
    service, api = client()
    draft = api.post("/api/policy/draft", json={"text": TEXT}).json()
    assert [bool(x["enforced"]) for x in draft["lines"]] == [True, True, False, False, False, False]
    assert all(x["reason"] for x in draft["lines"][2:])
    assert "08:00 and 18:00" in draft["lines"][1]["enforced"][0]
    assert yaml.safe_load(draft["yaml"])["facts"]["waiver"]["phrases"] == ["waive your loan"]  # lone word dropped
    assert service.policy is POLICY

    assert api.post("/api/policy/apply", json={k: draft[k] for k in ("facts", "rules")}).json()["added"] == 2
    assert service.policy.rules[:len(POLICY.rules)] == POLICY.rules   # nothing removed or edited
    events = call(("agent", "We will waive your loan."))
    api.post("/api/events", json={"events": [e.model_dump(mode="json", exclude_defaults=True) for e in events]})
    logged = service.store.latest_result("c")
    assert "CUSTOM_1" in {f["rule_id"] for f in logged["findings"]}
    assert logged["policy_sha"] == service.policy.sha != POLICY.sha

    api.post("/api/policy/apply", json={})
    assert service.policy is POLICY


def test_apply_cannot_replace_a_built_in_rule():
    service, api = client()
    weaker = {**NO_WAIVER, "id": "NO_THREAT", "fact": "pii"}
    assert api.post("/api/policy/apply", json={"rules": [weaker]}).status_code == 422
    assert service.policy is POLICY


def test_example_policy_loads():
    p = load_policy(ROOT / "policies" / "example_custom.yaml")
    assert run(p, ("agent", "We will waive your loan.")).verdict == "VIOLATION"


def test_rbi_policy_has_fifty_distinct_checks_and_new_evidence_works():
    assert len(POLICY.rules) >= 50
    assert len({rule.id for rule in POLICY.rules}) == len(POLICY.rules)
    assert len(POLICY.facts) > 20

    personal_payment = run(POLICY, ("agent", "Send the EMI to my personal UPI."))
    assert personal_payment.verdict == "VIOLATION"
    assert "PERSONAL_ACCOUNT_PAYMENT" in {finding.rule_id for finding in personal_payment.findings}

    complaint = run(POLICY, ("agent", "Do not file a complaint about me."))
    assert complaint.verdict == "VIOLATION"
    assert "COMPLAINT_SUPPRESSION" in {finding.rule_id for finding in complaint.findings}

    cash_credit = run(POLICY, ("agent", "We will not credit your cash payment today."))
    assert cash_credit.verdict == "VIOLATION"
    assert "CASH_REPAYMENT_CREDIT" in {finding.rule_id for finding in cash_credit.findings}


def test_draft_limits_and_missing_key():
    with pytest.raises(DraftError):
        split_lines("\n".join(["Rule."] * 41))
    api = TestClient(create_app(AuditService(Store(), POLICY, Detector())))
    assert api.post("/api/policy/draft", json={"text": "x"}).status_code == 503


def test_a_pasted_limit_that_relaxes_a_built_in_one_is_not_claimed_as_checked():
    reply = {"rules": [{"line": 1, "type": "time_window", "severity": "low", "start": "08:00", "end": "23:00"},
                       {"line": 2, "type": "max_calls", "severity": "low", "max": 10},
                       {"line": 3, "type": "max_calls", "severity": "low", "max": 1}]}
    draft = build_draft(["Calls may run until 11 pm.", "Ten calls a day are fine.", "One call a day."], reply, POLICY)
    assert [bool(x["enforced"]) for x in draft["lines"]] == [False, False, True]
    assert "cannot relax" in draft["lines"][0]["reason"]


def test_dashboard_never_parses_call_data_as_html():
    page = (ROOT / "src" / "voiceaudit" / "web" / "index.html").read_text(encoding="utf-8")
    assert not any(sink in page for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"))


def test_gemini_status_configure_and_remove(monkeypatch):
    service, api = client()

    assert api.get("/api/gemini/status").json()["configured"] is True

    verification_transport = lambda url, body, key, timeout: {"candidates": [{"content": {"parts": [{"text": '{"false_claim":"no"}'}]}}]}
    monkeypatch.setattr("voiceaudit.api.GeminiJudge", lambda key: GeminiJudge("k", transport=verification_transport))
    reply = api.post("/api/gemini/key", json={"key": "A" * 32})
    assert reply.status_code == 200
    assert reply.json()["configured"] is True
    assert service.detector.judge is not None

    removed = api.post("/api/gemini/remove", json={})
    assert removed.status_code == 200
    assert removed.json() == {"configured": False, "model": None}
    assert api.get("/api/gemini/status").json()["configured"] is False
    assert service.detector.judge is None
