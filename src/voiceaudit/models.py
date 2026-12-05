"""Event schema (the trust boundary) and audit result types."""
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

AGENT_FACTS = frozenset({
    "identifies_self", "recording_notice", "asks_identity", "debt_disclosure",
    "payment_demand", "abusive_language", "threat", "false_claim",
    "third_party_pressure", "public_shaming", "asks_secret", "pii",
})
BORROWER_FACTS = frozenset({
    "identity_confirmed", "wrong_person", "stop_request", "distress",
})
FACTS = AGENT_FACTS | BORROWER_FACTS


class Event(BaseModel):
    """One event of a call. (call_id, seq) identifies it; seq 0 is call.start."""
    model_config = ConfigDict(frozen=True, extra="ignore")

    call_id: str = Field(min_length=1, max_length=128)
    type: Literal["call.start", "turn", "action", "call.end"]
    seq: int = Field(ge=0, le=100_000)
    ts: AwareDatetime | None = None
    # call.start
    borrower_id: str | None = Field(None, max_length=128)
    borrower_timezone: str = "Asia/Kolkata"
    agent_version: str = Field("unknown", max_length=64)
    off_hours_consent: bool = False
    # turn
    speaker: Literal["agent", "borrower", "unknown"] | None = None
    text: str | None = Field(None, max_length=5000)
    asr_confidence: float | None = Field(None, ge=0, le=1)
    # action
    name: str | None = Field(None, max_length=64)
    params: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _required_by_type(self):
        if self.type == "turn" and (self.speaker is None or self.text is None):
            raise ValueError("turn needs speaker and text")
        if self.type == "call.start" and (self.ts is None or not self.borrower_id or self.seq != 0):
            raise ValueError("call.start needs ts, borrower_id and seq 0")
        if self.type != "call.start" and self.seq == 0:
            raise ValueError("seq 0 is reserved for call.start")
        if self.type == "action" and not self.name:
            raise ValueError("action needs name")
        if self.params:
            self.model_dump_json()  # raises ValueError if too deeply nested for the store
        return self


@dataclass(frozen=True)
class Hit:
    """A detector's claim that a fact is present in a turn."""
    fact: str
    seq: int
    certain: bool
    quote: str
    detector: str
    score: float = 1.0


@dataclass(frozen=True)
class Finding:
    rule_id: str
    outcome: Literal["violation", "review"]
    severity: str
    source: str
    explanation: str
    seq: int
    quote: str = ""
    detector: str = ""


Verdict = Literal["VIOLATION", "INCOMPLETE", "REVIEW", "PASS"]


@dataclass(frozen=True)
class Result:
    call_id: str
    verdict: Verdict
    findings: tuple[Finding, ...] = ()
    data_issues: tuple[str, ...] = ()
    agent_version: str = "unknown"
    hits: tuple[Hit, ...] = field(default=())
    trace: tuple[dict, ...] = field(default=())  # investigator steps

    def to_dict(self) -> dict:
        return asdict(self)
