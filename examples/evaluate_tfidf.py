"""Train a small TF-IDF + logistic regression model and evaluate it on every LexTrust track.

usage: lextrust download && lextrust build && python examples/evaluate_tfidf.py
Runs on CPU in a few minutes. The model sees the full document (input budget: full document).
"""

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import lextrust
from lextrust.constants import NUM_LABELS

docs = lextrust.load_benchmark("scotus", split="train")
model = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=100_000),
                      LogisticRegression(C=10, max_iter=2000))
model.fit(docs.text.tolist(), docs.label.tolist())
assert list(model.classes_) == list(range(NUM_LABELS))   # every issue area occurs in the training split

report = lextrust.evaluate(model.predict_proba, name="example_tfidf_lr", seed=0, input_budget="full document",
                           n_boot=1000)
print("accuracy:", round(report["classification_test"]["accuracy"]["mean"], 4))
print("ECE:", round(report["calibration_test"]["ece"]["mean"], 4))
print(json.dumps(report["robustness"]["contrasts"], indent=1))
