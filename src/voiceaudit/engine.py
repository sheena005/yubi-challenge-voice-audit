"""Deterministic rule engine: time-ordered rules over detected facts.

Hits are three-valued: certain, uncertain, or absent. A rule reports `violation`
only when it is broken using certain hits alone, and `review` when the answer
depends on an uncertain hit or on data that is missing.
"""
import hashlib
from dataclasses import replace
from datetime import datetime, time
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import FACTS, Event, Finding, Hit

REQUIRED = {
    "never": ("fact",),
    "require_before": ("fact", "before"),
    "forbid_after": ("trigger", "fact"),
    "time_window": ("start", "end"),
    "action_limit": ("action", "param", "max"),
    "max_calls": ("max",),
}


class CustomFact(BaseModel):
    """A behaviour the policy defines itself. Without phrases only the LLM can see it."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    speaker: Literal["agent", "borrower"]
    meaning: str = Field(min_length=10, max_length=200)
    # plain words, not regular expressions: a user's file must not be able to hang the auditor
    phrases: tuple[Annotated[str, Field(min_length=3, max_length=80)], ...] = Field((), max_length=12)


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    type: Literal["never", "require_before", "forbid_after", "time_window", "action_limit", "max_calls"]
    severity: Literal["critical", "high", "medium", "low"]
    source: str
    description: str
    fact: str | None = None
    before: str | None = None
    trigger: str | None = None
    start: time | None = None
    end: time | None = None
    action: str | None = None
    param: str | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _check(self):
        missing = [k for k in REQUIRED[self.type] if getattr(self, k) is None]
        if missing:
            raise ValueError(f"rule {self.id}: {self.type} needs {missing}")
        if self.type == "time_window" and not self.start < self.end:
            raise ValueError(f"rule {self.id}: start must be before end")
        return self

    @property
    def facts(self) -> tuple[str, ...]:
        return tuple(f for f in (self.fact, self.before, self.trigger) if f is not None)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    version: str
    facts: dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{2,39}$")], CustomFact] = Field({}, max_length=50)
    rules: tuple[Rule, ...] = Field(max_length=100)

    @model_validator(mode="after")
    def _consistent(self):
        clash = sorted(FACTS & self.facts.keys())
        if clash:
            raise ValueError(f"custom facts reuse built-in names: {clash}")
        for rule in self.rules:
            # A misspelled fact would never fire and silently pass every call.
            for name in rule.facts:
                if name not in FACTS and name not in self.facts:
                    raise ValueError(f"rule {rule.id}: unknown fact {name!r}")
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate rule id")
        return self

    @property
    def obligations(self) -> frozenset[str]:
        return frozenset(r.fact for r in self.rules if r.type == "require_before")

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def llm_only(self, name: str) -> bool:
        return name in self.facts and not self.facts[name].phrases


def load_policy(path: str | Path) -> Policy:
    return Policy.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def evaluate(policy: Policy, starts: list[Event], events: list[Event], hits: list[Hit],
             gaps: set[int], prior_calls_today: int = 0) -> list[Finding]:
    """`events` and `hits` may be in any order; `gaps` are missing sequence numbers."""
    by_fact: dict[str, list[Hit]] = {}
    for h in sorted(hits, key=lambda h: (h.seq, not h.certain, h.fact, h.quote, h.detector)):
        by_fact.setdefault(h.fact, []).append(h)

    findings: list[Finding] = []
    for rule in policy.rules:
        found = _CHECKS[rule.type](rule, starts, events, by_fact, gaps, prior_calls_today)
        # "Never said it" rests on the LLM alone when there are no phrases: that cannot accuse.
        if rule.type == "require_before" and policy.llm_only(rule.fact):
            found = [replace(f, outcome="review") for f in found]
        findings += found
    return findings


def _finding(rule: Rule, outcome: str, seq: int, hit: Hit | None = None, note: str = "") -> Finding:
    return Finding(rule.id, outcome, rule.severity, rule.source,
                   rule.description + (f" ({note})" if note else ""),
                   seq, hit.quote if hit else "", hit.detector if hit else "")


def _one_per_turn(findings: list[Finding]) -> list[Finding]:
    """Keep one finding per turn, preferring a violation over a review."""
    best: dict[int, Finding] = {}
    for f in findings:
        if f.seq not in best or (f.outcome == "violation" and best[f.seq].outcome == "review"):
            best[f.seq] = f
    return [best[s] for s in sorted(best)]


def _never(rule, starts, events, by_fact, gaps, prior):
    return _one_per_turn([_finding(rule, "violation" if h.certain else "review", h.seq, h)
                          for h in by_fact.get(rule.fact, [])])


def _require_before(rule, starts, events, by_fact, gaps, prior):
    required = by_fact.get(rule.fact, [])
    out = []
    for target in by_fact.get(rule.before, []):
        earlier = [r for r in required if r.seq <= target.seq]
        if any(r.certain for r in earlier):
            break  # satisfied for this and every later target
        if earlier:
            out.append(_finding(rule, "review", target.seq, target, f"unsure that {rule.fact} happened"))
        elif any(g < target.seq for g in gaps):
            # The required statement may be in a turn we never received.
            out.append(_finding(rule, "review", target.seq, target, "earlier turns are missing"))
        else:
            out.append(_finding(rule, "violation" if target.certain else "review", target.seq, target))
        if out[-1].outcome == "violation":
            break
    return out


def _forbid_after(rule, starts, events, by_fact, gaps, prior):
    triggers = by_fact.get(rule.trigger, [])
    out = []
    for h in by_fact.get(rule.fact, []):
        earlier = [t for t in triggers if t.seq < h.seq]
        if earlier:
            sure = h.certain and any(t.certain for t in earlier)
            out.append(_finding(rule, "violation" if sure else "review", h.seq, h,
                                f"after {rule.trigger} at turn {earlier[0].seq}"))
    return _one_per_turn(out)


def _time_window(rule, starts, events, by_fact, gaps, prior):
    for start in starts:
        if start.off_hours_consent:
            continue
        zone = ZoneInfo(start.borrower_timezone)
        stamped: list[tuple[int, datetime]] = [(e.seq, e.ts) for e in [start, *events] if e.ts]
        for seq, ts in sorted(stamped):
            local = ts.astimezone(zone).time()
            if not rule.start <= local <= rule.end:
                return [_finding(rule, "violation", seq, note=f"borrower local time {local:%H:%M}")]
    return []


def _action_limit(rule, starts, events, by_fact, gaps, prior):
    out = []
    for e in events:
        if e.type != "action" or e.name != rule.action:
            continue
        value = (e.params or {}).get(rule.param)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            out.append(_finding(rule, "review", e.seq, note=f"{rule.param} is not a number"))
        elif not value <= rule.max:  # `not <=` also catches NaN
            out.append(_finding(rule, "violation", e.seq, note=f"{rule.param}={value}, limit {rule.max:g}"))
    return _one_per_turn(out)


def _max_calls(rule, starts, events, by_fact, gaps, prior):
    if starts and prior + 1 > rule.max:
        return [_finding(rule, "violation", 0, note=f"call number {prior + 1} to this borrower today")]
    return []


_CHECKS = {
    "never": _never,
    "require_before": _require_before,
    "forbid_after": _forbid_after,
    "time_window": _time_window,
    "action_limit": _action_limit,
    "max_calls": _max_calls,
}
