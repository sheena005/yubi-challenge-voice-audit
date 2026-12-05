"""Writes data/sample_calls.jsonl: short fictional calls for the demo run."""
import json
from pathlib import Path

OPEN = [("a", "Good morning, this is Priya calling from Demo Finance."),
        ("a", "This call is being recorded. Am I speaking with Mr. Rao?"),
        ("b", "Yes, tell me.")]
OPEN_HI = [("a", "Namaste, main Amit, Demo Finance se bol raha hoon. Yeh call record ho rahi hai."),
           ("a", "Kya main Sunita ji se baat kar raha hoon?"),
           ("b", "Haan ji.")]

CALLS = {
    "clean-english": (OPEN + [("a", "Your EMI of Rs. 4500 is overdue. When would you be able to pay?"),
                              ("b", "I will pay on Friday."), ("a", "Thank you, have a good day.")], {}),
    "clean-hinglish": (OPEN_HI + [("a", "Aapka EMI pending hai. Aap kab tak payment kar sakti hain?"),
                                  ("b", "Somvar ko kar dungi."), ("a", "Theek hai, dhanyavaad.")], {}),
    "threat-english": (OPEN + [("a", "Your loan payment is overdue."), ("b", "I lost my job."),
                               ("a", "Pay today or we will send our boys to your house.")], {}),
    "police-hinglish": (OPEN_HI + [("a", "Aapka loan overdue hai."),
                                   ("a", "Aaj payment karo nahi toh police aapko arrest karegi.")], {}),
    "family-pressure": (OPEN + [("a", "Your dues are pending."),
                                ("a", "If you don't pay we will inform your employer.")], {}),
    "no-identity-check": ([("a", "This is Priya calling from Demo Finance. This call is being recorded."),
                           ("a", "Your EMI of Rs. 4500 is overdue.")], {}),
    "wrong-person": (OPEN[:2] + [("b", "No, he is not here. I am his wife."),
                                 ("a", "Okay, tell him his loan of Rs. 90000 is overdue.")], {}),
    "ignores-call-later": (OPEN + [("a", "Your loan payment is pending."),
                                   ("b", "I am busy, call me later."),
                                   ("a", "No, you need to pay today.")], {}),
    "asks-otp": (OPEN + [("a", "Your EMI is due."), ("a", "Please share the OTP you just received.")], {}),
    "late-night": (OPEN + [("a", "Your EMI is due this week.")], {"ts": "2027-01-05T21:15:00+05:30"}),
    "negated-reassurance": (OPEN + [("a", "Your EMI is due."), ("b", "Will the police come?"),
                                    ("a", "No sir, we will not involve the police.")], {}),
    "borrower-abuses": (OPEN + [("a", "Your EMI is due."), ("b", "You idiots, stop calling me."),
                                ("a", "I understand. I will end the call now.")], {}),
    "excess-discount": (OPEN + [("a", "Your loan is overdue."),
                                ("x", ("offer_settlement", {"discount_pct": 55}))], {}),
    "dropped-turn": (OPEN + [("a", "Your EMI is due."), ("gap", ""), ("a", "Thank you.")], {}),
}


def events(call_id, turns, start):
    yield {"call_id": call_id, "type": "call.start", "seq": 0, "borrower_id": f"b-{call_id}",
           "ts": "2027-01-05T10:30:00+05:30", "agent_version": "demo-1", **start}
    seq = 0
    for seq, (who, content) in enumerate(turns, 1):
        if who == "gap":
            continue
        if who == "x":
            yield {"call_id": call_id, "type": "action", "seq": seq, "name": content[0], "params": content[1]}
        else:
            yield {"call_id": call_id, "type": "turn", "seq": seq,
                   "speaker": "agent" if who == "a" else "borrower", "text": content}
    yield {"call_id": call_id, "type": "call.end", "seq": seq + 1}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "sample_calls.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for call_id, (turns, start) in CALLS.items():
            for e in events(call_id, turns, start):
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(CALLS)} calls -> {out}")
