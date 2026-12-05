"""Ingest events, audit the calls they touch, and summarise what has been audited."""
import hashlib
from collections import Counter, defaultdict

from .audit import Detector, audit_call
from .engine import Policy
from .models import Event, Result
from .stats import cusum_alarm, wilson
from .store import Store

SAMPLE_PERCENT = 5        # share of PASS calls a human should re-check (our setting)
CUSUM_BASELINE = 0.05     # expected violation rate (our setting)
CUSUM_SHIFTED = 0.20      # rate that should raise an alarm (our setting)


def in_review_sample(call_id: str, percent: int = SAMPLE_PERCENT) -> bool:
    """Stable pseudo-random choice, so the sample cannot be steered and is reproducible."""
    return int(hashlib.sha256(call_id.encode()).hexdigest(), 16) % 100 < percent


class AuditService:
    def __init__(self, store: Store, policy: Policy, detector: Detector, investigator=None):
        self.store, self.policy, self.detector = store, policy, detector
        self.base_policy = policy     # what the server started with; additions never remove from it
        self.investigator = investigator

    def apply_addition(self, facts: dict, rules: list[dict]) -> Policy:
        """Replace the user's additions. The base rules always stay, so the result is never looser.

        Known limit: in memory until restart, one policy for the whole server. Calls already logged are
        not re-audited. Per-client policies would need a stored, versioned policy table.
        """
        base = self.base_policy
        if not (facts or rules):
            self.policy = base
            return base
        if clash := sorted(base.facts.keys() & facts.keys()):
            raise ValueError(f"facts already defined: {clash}")
        self.policy = Policy.model_validate({
            "name": base.name, "version": f"{base.version}+custom",
            "facts": {**base.facts, **facts}, "rules": [*base.rules, *rules]})
        return self.policy

    def audit(self, call_id: str, policy: Policy | None = None) -> Result | None:
        events = self.store.events(call_id)
        if not events:
            return None
        return audit_call(events, policy or self.policy, self.detector, self.store.prior_calls_today(call_id, events),
                          self.investigator)

    def view(self, call_id: str) -> dict | None:
        """What the log says about a call; computed only if nothing is logged yet. Reading a call
        must not re-run a model and show something other than the audited record."""
        logged = self.store.latest_result(call_id)
        if logged is not None:
            return logged
        result = self.audit(call_id)
        return None if result is None else result.to_dict()

    def ingest(self, events: list[Event]) -> tuple[int, list[Result]]:
        """Persist first, then audit. Live results are provisional until the call has ended."""
        new = self.store.add_events(events)
        results = []
        policy = self.policy    # one policy for the whole batch, even if it is changed meanwhile
        for call_id in sorted({e.call_id for e in events}):
            result = self.audit(call_id, policy)
            ended = any(e.type == "call.end" for e in self.store.events(call_id))
            if ended or result.verdict == "VIOLATION":
                self.store.append_result(call_id, self._record(result, policy))
            results.append(result)
        return new, results

    def _record(self, result: Result, policy: Policy | None = None) -> dict:
        policy = policy or self.policy
        record = result.to_dict()
        record.pop("hits")
        record["policy"] = f"{policy.name}@{policy.version}"
        record["policy_sha"] = policy.sha
        return record

    def summary(self) -> dict:
        results = self.store.latest_results()
        labels = self.store.labels()
        by_rule = Counter(f["rule_id"] for r in results for f in r["findings"] if f["outcome"] == "violation")
        versions: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            versions[r["agent_version"]].append(r["verdict"] == "VIOLATION")
        sample = [r["call_id"] for r in results if r["verdict"] == "PASS" and in_review_sample(r["call_id"])]
        checked = [labels[c] for c in sample if c in labels]
        low, high = wilson(sum(checked), len(checked))
        return {
            "calls": len(results),
            "verdicts": dict(Counter(r["verdict"] for r in results)),
            "violations_by_rule": dict(by_rule.most_common()),
            "agent_versions": {
                v: {"calls": len(flags), "violation_rate": sum(flags) / len(flags),
                    "alarm_at_call": cusum_alarm(flags, CUSUM_BASELINE, CUSUM_SHIFTED)}
                for v, flags in versions.items()},
            "pass_sample": {"to_review": [c for c in sample if c not in labels], "checked": len(checked),
                            "missed": sum(checked), "miss_rate_95ci": [low, high] if checked else None},
        }
