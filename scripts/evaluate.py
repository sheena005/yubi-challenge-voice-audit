"""Per-fact precision and recall on held-out utterances, comparing detector layers.

    python scripts/evaluate.py [data/test.txt ...] [--json out.json]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from voiceaudit.classifier import read_examples
from voiceaudit.detectors import build_detector
from voiceaudit.models import Event
from voiceaudit.stats import wilson

ROOT = Path(__file__).resolve().parents[1]


def measure(examples, detector):
    """Two readings per fact. strict: only certain hits count (what drives VIOLATION).
    flagged: certain or uncertain (what drives VIOLATION or REVIEW)."""
    counts: dict[str, Counter] = {}
    facts = sorted({f for _, labels, _ in examples for f in labels})
    noisy_negatives = negatives = 0
    for speaker, labels, text in examples:
        turn = Event(call_id="e", type="turn", seq=1, speaker=speaker, text=text)
        hits = detector.detect(turn, None)
        certain = {h.fact for h in hits if h.certain}
        flagged = {h.fact for h in hits}
        if not labels:
            negatives += 1
            noisy_negatives += bool(flagged & set(facts))
        for fact in facts:
            c = counts.setdefault(fact, Counter())
            truth = fact in labels
            c["support"] += truth
            for name, got in (("strict", fact in certain), ("flagged", fact in flagged)):
                c[name + "_tp"] += truth and got
                c[name + "_fp"] += got and not truth
    return counts, noisy_negatives, negatives


def summary(counts, name):
    total = sum(counts.values(), Counter())
    tp, fp, n = total[name + "_tp"], total[name + "_fp"], total["support"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n if n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "precision_ci": wilson(tp, tp + fp),
            "recall": recall, "recall_ci": wilson(tp, n), "f1": f1, "tp": tp, "fp": fp, "support": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=[str(ROOT / "data" / "test.txt")])
    ap.add_argument("--json")
    ap.add_argument("--per-fact", action="store_true")
    args = ap.parse_args()
    report = {}
    for path in args.files:
        examples = read_examples(path)
        print(f"\n{Path(path).name}: {len(examples)} utterances")
        for layer, use_clf in (("patterns", False), ("patterns+classifier", True)):
            counts, noisy, negatives = measure(examples, build_detector(use_clf))
            report[f"{Path(path).name}:{layer}"] = {
                "strict": summary(counts, "strict"), "flagged": summary(counts, "flagged"),
                "negatives_raising_a_flag": [noisy, negatives]}
            for name in ("strict", "flagged"):
                s = summary(counts, name)
                print(f"  {layer:20} {name:8} P={s['precision']:.2f} R={s['recall']:.2f} "
                      f"(95% CI {s['recall_ci'][0]:.2f}-{s['recall_ci'][1]:.2f}) F1={s['f1']:.2f}")
            print(f"  {layer:20} clean utterances that raised any flag: {noisy}/{negatives}")
            if args.per_fact:
                for fact, c in counts.items():
                    print(f"      {fact:22} n={c['support']:2} certain tp={c['strict_tp']:2} fp={c['strict_fp']:2}"
                          f"  flagged tp={c['flagged_tp']:2} fp={c['flagged_fp']:2}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
