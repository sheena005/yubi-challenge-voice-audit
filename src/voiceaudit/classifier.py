"""Character/word n-gram logistic regression for paraphrases the patterns miss.

Trained at start-up from data/train.txt (a few seconds), so there is no model file to ship,
pin or unpickle. Thresholds come from cross-validation on the training data.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_union

from .models import Event, Hit
from .patterns import NEGATABLE, SATISFIERS, normalise, sentences

TRAIN_FILE = Path(__file__).parent / "data" / "train.txt"
TARGET = 0.90        # precision wanted to call a fact certain; recall wanted to raise doubt
MIN_LOW = 0.35       # below this the model says nothing
# A doubt about an obligation ("did they say the call is recorded?") can never grant a PASS and is
# only consulted when no certain evidence exists, so it is cheap; missing it accuses wrongly.
OBLIGATION_LOW = 0.15


def read_examples(path: str | Path) -> list[tuple[str, frozenset[str], str]]:
    """(speaker, labels, text) triples from a "# speaker labels" file."""
    examples, speaker, labels = [], None, frozenset()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            parts = line.split()
            if len(parts) == 3 and parts[1] in ("agent", "borrower"):
                speaker = parts[1]
                labels = frozenset() if parts[2] == "-" else frozenset(parts[2].split(","))
        elif line and speaker:
            examples.append((speaker, labels, line))
    return examples


def _features():
    return make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
                      TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))


def _logistic():
    # liblinear is single-threaded: lbfgs took 5x longer in a container on a busy machine
    return LogisticRegression(C=10, class_weight="balanced", solver="liblinear", random_state=0)


def _thresholds(scores: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    high, low = 1.01, MIN_LOW
    for t in np.unique(scores)[::-1]:
        picked = scores >= t
        if truth[picked].mean() >= TARGET:
            high = float(t)
    for t in np.unique(scores):
        if truth[scores >= t].sum() / truth.sum() >= TARGET:
            low = float(t)
    low = max(MIN_LOW, min(low, high))
    return low, max(high, 0.5)


class Classifier:
    """One shared vectoriser per speaker and one weight matrix, so a turn is tokenised once.

    (Separate pipelines per fact cost about 15 ms a turn; this costs about 1 ms.)
    """

    def __init__(self, train_file: str | Path = TRAIN_FILE):
        examples = read_examples(train_file)
        self.thresholds: dict[str, tuple[float, float]] = {}
        self.speakers: dict[str, tuple] = {}
        for speaker in ("agent", "borrower"):
            rows = [(labels, normalise(text)) for s, labels, text in examples if s == speaker]
            texts = [t for _, t in rows]
            features = _features().fit(texts)
            matrix = features.transform(texts)
            facts = sorted({f for labels, _ in rows for f in labels})
            weights, biases = [], []
            for fact in facts:
                truth = np.array([fact in labels for labels, _ in rows])
                folds = StratifiedKFold(5, shuffle=True, random_state=0)
                # Known limit: folds share the vocabulary and IDF (no labels in either). Refitting them per
                # fold and fact took 19 s at start-up; do that again only if thresholds look optimistic.
                scores = cross_val_predict(_logistic(), matrix, truth, cv=folds, method="predict_proba")[:, 1]
                self.thresholds[fact] = _thresholds(scores, truth)
                model = _logistic().fit(matrix, truth)
                weights.append(model.coef_[0])
                biases.append(model.intercept_[0])
            self.speakers[speaker] = (features, facts, np.array(weights).T, np.array(biases))

    def score(self, speaker: str, texts: list[str]) -> dict[str, np.ndarray]:
        """fact -> probability per text. An unknown speaker is scored as both."""
        out = {}
        for name in ("agent", "borrower") if speaker == "unknown" else (speaker,):
            features, facts, weights, biases = self.speakers[name]
            margins = np.asarray(features.transform(texts) @ weights) + biases
            out.update(zip(facts, (1 / (1 + np.exp(-margins))).T))
        return out

    def hits(self, turn: Event) -> list[Hit]:
        pieces = sentences(turn.text)
        if not pieces:
            return []
        out = []
        for fact, scores in self.score(turn.speaker, [normalise(p) for p in pieces]).items():
            low, high = self.thresholds[fact]
            if fact in SATISFIERS:
                low = min(low, OBLIGATION_LOW)
            best = int(scores.argmax())
            value = float(scores[best])
            if value < low:
                continue
            # The model cannot grant credit for an obligation, and cannot read negation reliably.
            denied = fact in NEGATABLE and any(w in normalise(pieces[best]).split()
                                               for w in ("not", "never", "nahi", "mat"))
            certain = (value >= high and fact not in SATISFIERS and not denied
                       and turn.speaker != "unknown")
            out.append(Hit(fact, turn.seq, certain, pieces[best], "classifier", round(value, 3)))
        return out


@lru_cache(maxsize=1)
def default_classifier() -> Classifier:
    return Classifier()
