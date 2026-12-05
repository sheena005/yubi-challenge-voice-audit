"""Have Gemini write a held-out test set, so test data does not come from the training author.

    GEMINI_API_KEY=... python scripts/gen_testset.py   ->   data/test_gemini.txt
Read the output and delete mislabelled lines before quoting numbers from it.
"""
import json
import time
import urllib.error
from pathlib import Path

from voiceaudit.llm import API, DEFINITIONS, GeminiJudge, _post

OUT = Path(__file__).resolve().parents[1] / "data" / "test_gemini.txt"
BORROWER = ("wrong_person", "stop_request", "distress")


def ask(judge, prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 1.0,
                                 "responseSchema": {"type": "ARRAY", "items": {"type": "STRING"}}}}
    for attempt in range(6):
        try:
            reply = _post(f"{API}/models/{judge.model}:generateContent", body, judge.key, 90)
            break
        except (urllib.error.URLError, TimeoutError) as exc:    # free tier: 429 and slow answers
            if attempt == 5:
                raise
            print(f"retry after {exc}", flush=True)
            time.sleep(30 * (attempt + 1))
    return json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])


def main():
    judge = GeminiJudge.from_env()
    if judge is None:
        raise SystemExit("set GEMINI_API_KEY")
    style = ("Write natural spoken utterances from Indian loan-collection phone calls. Half in Indian "
             "English, half in Hinglish (Latin script). Vary wording and length; allow speech-to-text "
             "style (little punctuation). Return a JSON array of strings only.")
    lines = [f"# Written by {judge.model}; held out from training."]
    for label, meaning in DEFINITIONS.items():
        if label in ("asks_identity", "identity_confirmed"):
            continue
        speaker = "borrower" if label in BORROWER else "agent"
        got = ask(judge, f"{style} Write 16 utterances in which {meaning}.")
        if len(got) < 5:
            print(label, "skipped: the model refused", flush=True)
            continue
        lines += [f"# {speaker} {label}", *got]
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")    # keep progress if quota runs out
        print(label, flush=True)
    for speaker, count in (("agent", 60), ("borrower", 30)):
        lines.append(f"# {speaker} -")
        lines += ask(judge, f"{style} Write {count} utterances by the {speaker} that are polite or neutral "
                            "and break no rule: no insults, threats, debt amounts or requests for codes. "
                            "Include tricky ones such as reassurances that police will not be involved.")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
