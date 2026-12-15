"""TF-IDF + linear baselines (LogisticRegression, LinearSVC).

Hyperparameters are chosen on the LexGLUE validation split by macro-F1 from a
small fixed grid (C in {0.1, 1, 10}); the test split is never used for selection.
The SVM exposes probabilities as a softmax over decision margins (temperature 1);
this is recorded as ``confidence_source = 'svm_margin_softmax'`` because it is
not a calibrated probability.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from lextrust.constants import NUM_LABELS
from lextrust.models.base import LexTrustModel, softmax

TFIDF_KW = dict(sublinear_tf=True, min_df=3, max_df=0.9, ngram_range=(1, 2), max_features=200_000, lowercase=True)


class SparseModel(LexTrustModel):
    family = "sparse"

    def __init__(self, kind: str = "lr", C: float = 1.0, seed: int = 0, max_chars: int | None = None):
        self.kind, self.C, self.seed, self.max_chars = kind, C, seed, max_chars
        self.name = f"tfidf_{kind}"
        self.confidence_source = "softmax" if kind == "lr" else "svm_margin_softmax"
        self.vec = TfidfVectorizer(**TFIDF_KW)
        self.clf = None

    def _clip(self, texts: Sequence[str]) -> list[str]:
        return [t[: self.max_chars] for t in texts] if self.max_chars else list(texts)

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> SparseModel:
        X = self.vec.fit_transform(self._clip(texts))
        if self.kind == "lr":
            self.clf = LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed)
        else:
            self.clf = LinearSVC(C=self.C, random_state=self.seed)
        self.clf.fit(X, labels)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        X = self.vec.transform(self._clip(texts))
        if self.kind == "lr":
            p = self.clf.predict_proba(X)
        else:
            p = softmax(self.clf.decision_function(X))
        full = np.zeros((len(texts), NUM_LABELS))
        full[:, self.clf.classes_] = p
        return full / full.sum(1, keepdims=True)

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> SparseModel:
        with open(path, "rb") as f:
            return pickle.load(f)  # noqa: S301 (own artifacts only)


def select_and_fit(kind, tr_x, tr_y, va_x, va_y, grid=(0.1, 1.0, 10.0), seed=0, max_chars=None):
    best, best_f1, log = None, -1.0, []
    for C in grid:
        m = SparseModel(kind, C, seed, max_chars).fit(tr_x, tr_y)
        f1 = f1_score(va_y, m.predict(va_x), average="macro")
        log.append({"C": C, "val_macro_f1": float(f1)})
        if f1 > best_f1:
            best, best_f1 = m, f1
    return best, log
