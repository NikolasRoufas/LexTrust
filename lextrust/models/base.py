"""Architecture-independent model interface used by every LexTrust evaluation track.

A model only has to map raw texts to class probabilities. Confidence is the
probability assigned to the predicted class; how that probability is obtained
(softmax over logits, Platt-free SVM margin softmax, LLM label-token
probabilities) is recorded in ``confidence_source`` and reported with results.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class LexTrustModel(ABC):
    name: str = "model"
    family: str = "unknown"          # sparse | encoder | concept | hierarchical | generative
    max_input_tokens: int | None = None
    confidence_source: str = "softmax"

    @abstractmethod
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), n_labels) whose rows sum to 1."""

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(-1)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "max_input_tokens": self.max_input_tokens,
            "confidence_source": self.confidence_source,
        }


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
