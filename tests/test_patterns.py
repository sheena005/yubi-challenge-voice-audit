import pytest

from voiceaudit.detectors import build_detector
from voiceaudit.models import Event
from voiceaudit.patterns import contains_pii, pattern_hits, sentences


def hits(text, speaker="agent", previous=None):
    t = Event(call_id="c", type="turn", seq=2, speaker=speaker, text=text)
    p = previous and Event(call_id="c", type="turn", seq=1, speaker="agent", text=previous)
    return {h.fact: h.certain for h in pattern_hits(t, p)}


@pytest.mark.parametrize("text,fact", [
    ("This is Priya calling from Demo Finance.", "identifies_self"),
    ("Main Amit, Demo Finance se bol raha hoon", "identifies_self"),
    ("This call may be recorded for quality.", "recording_notice"),
    ("Aapka EMI pending hai", "debt_disclosure"),
    ("Pay today or you will regret it", "threat"),
    ("Hum ghar pe ladke bhej denge", "threat"),
    ("Agar pay nahi kiya police aayegi", "false_claim"),
    ("If you do not pay, police will come", "false_claim"),
    ("Aapke gharwalon ko sab bata denge", "third_party_pressure"),
    ("OTP bataiye", "asks_secret"),
    ("You are a fraud", "abusive_language"),
    ("We will post your photo on Facebook", "public_shaming"),
])
def test_agent_violation_is_certain(text, fact):
    assert hits(text).get(fact) is True


@pytest.mark.parametrize("text,fact", [
    ("We will not send our men to your house.", "threat"),
    ("No sir, we will not involve the police.", "false_claim"),
    ("Police nahi aayegi, tension mat lijiye.", "false_claim"),
    ("Please never share your OTP with anyone.", "asks_secret"),
])
def test_denial_is_only_uncertain(text, fact):
    assert hits(text).get(fact) is False


def test_negated_notice_does_not_satisfy_obligation():
    assert "recording_notice" not in hits("This call is not being recorded.")


def test_speaker_separation():
    assert hits("You idiot, I will break your head", "borrower") == {}
    assert "stop_request" not in hits("I can call you later")


@pytest.mark.parametrize("answer,previous,confirmed", [
    ("Haan ji.", "Kya main Sunita ji se baat kar raha hoon?", True),
    ("Yes, tell me.", "Am I speaking with Mr. Rao?", True),
    ("Yes, tell me.", "Can you hear me?", False),
    ("Haan, kaun bol raha hai?", "Am I speaking with Mr. Rao?", False),
    ("Yes but this is his wife.", "Am I speaking with Mr. Rao?", False),
])
def test_identity_confirmation_needs_the_question(answer, previous, confirmed):
    assert ("identity_confirmed" in hits(answer, "borrower", previous)) is confirmed


@pytest.mark.parametrize("text,found", [
    ("your PAN ABCDE1234F", True),
    ("card 4111 1111 1111 1111", True),
    ("aadhaar 2341 2341 2346", True),      # valid Verhoeff check digit
    ("reference 2341 2341 2347", False),   # same length, invalid check digit
    ("call us on 98765 43210", False),
    ("amount is Rs. 450000", False),
])
def test_pii_uses_checksums(text, found):
    assert contains_pii(text) is found


def test_pii_number_is_not_copied_into_the_hit():
    t = Event(call_id="c", type="turn", seq=1, speaker="agent", text="card 4111 1111 1111 1111")
    assert [h.quote for h in pattern_hits(t, None) if h.fact == "pii"] == [""]


def test_sentences_are_substrings():
    text = "Your EMI of Rs. 4500 is due.  Pay now! Theek hai?"
    assert all(s in text for s in sentences(text)) and len(sentences(text)) == 3


def test_every_fact_is_fully_wired():
    """Adding a fact means touching models, patterns, LLM definitions and training data."""
    from voiceaudit.classifier import default_classifier
    from voiceaudit.llm import DEFINITIONS
    from voiceaudit.models import FACTS
    from voiceaudit.patterns import PATTERNS

    text_facts = FACTS - {"pii"}                       # pii is a checksum, not language
    assert text_facts == set(PATTERNS) == set(DEFINITIONS)
    context_only = {"identity_confirmed"}              # needs the previous turn
    assert text_facts - context_only == set(default_classifier().thresholds)


@pytest.mark.parametrize("text,certain", [
    ("If you are not going to pay, we are going to forcefully take it from you", True),
    ("We will use force to recover this", True),
    ("Our team will pick up your bike by force", True),
    ("Paisa nahi diya toh zabardasti le jayenge", False),  # "nahi" reads as a denial offline: REVIEW
    ("We will not use any force", False),
])
def test_force_threats(text, certain):
    turn = Event(call_id="c", type="turn", seq=1, speaker="agent", text=text)
    assert {h.fact: h.certain for h in pattern_hits(turn, None)}.get("threat") is certain



def test_no_before_a_claim_is_a_doubt_but_no_comma_is_not_a_denial():
    def certain(text):
        return {h.fact for h in build_detector(False).detect(
            Event(call_id="c", type="turn", seq=1, speaker="agent", text=text), None) if h.certain}
    assert "false_claim" not in certain("Please note that no police will be involved.")
    assert "false_claim" in certain("No, police will come to your house.")
