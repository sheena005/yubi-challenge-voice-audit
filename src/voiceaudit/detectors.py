"""Layered perception: patterns, then a local classifier, then an optional LLM.

The LLM settles doubts, and screens every agent turn for breaches the offline layers did not see.
"""
from dataclasses import replace

from .classifier import Classifier, default_classifier
from .engine import Policy
from .llm import INJECTION, GeminiJudge, LLMError, ProviderJudge
from .models import Event, Hit
from .patterns import NEGATABLE, custom_hits, pattern_hits


class Detector:
    def __init__(self, classifier: Classifier | None = None, judge: GeminiJudge | None = None,
                 settle: bool = True):
        # settle=False: the LLM only screens; doubts are left for the investigator
        self.classifier, self.judge, self.settle = classifier, judge, settle

    def detect(self, turn: Event, previous: Event | None, policy: Policy | None = None) -> list[Hit]:
        custom = policy.facts if policy else {}
        hits = {h.fact: h for h in pattern_hits(turn, previous)}
        if custom:
            hits.update({h.fact: h for h in custom_hits(turn, custom, policy.obligations)})
        if self.classifier is not None:
            # A later layer only adds facts; it never overrides what a pattern concluded.
            for h in self.classifier.hits(turn):
                hits.setdefault(h.fact, h)
        if "wrong_person" in hits:
            hits.pop("identity_confirmed", None)
        if self.judge is not None and turn.speaker != "unknown":
            self._resolve(turn, previous, hits, custom)
        return sorted(hits.values(), key=lambda h: h.fact)

    def _resolve(self, turn: Event, previous: Event | None, hits: dict[str, Hit], custom: dict) -> None:
        unsure = [f for f, h in hits.items() if self.settle and not h.certain and f != "pii"]
        # Breach facts nobody flagged: a wording the offline layers do not know must not slip through.
        screened = NEGATABLE if turn.speaker == "agent" else set()
        screened = screened | {n for n, f in custom.items() if f.speaker == turn.speaker}
        unseen = sorted(screened - hits.keys())
        context = previous.text if previous else ""
        # Text that talks to the auditor is not sent: the doubt stays for a human.
        if not (unsure or unseen) or INJECTION.search(turn.text) or INJECTION.search(context):
            return
        try:
            answers = self.judge.judge(turn.text, turn.speaker, context, unsure + unseen,
                                       {n: f.meaning for n, f in custom.items()})
        except LLMError as exc:
            exc.hits = sorted(hits.values(), key=lambda h: h.fact)  # offline findings still count
            raise
        for fact, answer in answers.items():
            if fact not in hits:
                if answer != "no":  # one unconfirmed opinion is a doubt, never an accusation
                    hits[fact] = Hit(fact, turn.seq, False, turn.text, "llm")
            elif answer == "yes":
                hits[fact] = replace(hits[fact], certain=True, detector=hits[fact].detector + "+llm")
            elif answer == "no":
                del hits[fact]


def build_detector(use_classifier: bool = True, use_llm: bool = False) -> Detector:
    return Detector(default_classifier() if use_classifier else None,
                    ProviderJudge.from_env() if use_llm else None)
