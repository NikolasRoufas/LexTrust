import pytest
from pydantic import ValidationError

from lextrust.datasets.schema import ChallengeExample, Span, sha256_text
from lextrust.validation import integrity as I

BASE = dict(id="lextrust-scotus-lexical-000001", source_document_id="lextrust-scotus-doc-00001", scdb_case_id="1991-001",
            source_url="u", jurisdiction="United States", court="SCOTUS", decision_date="1992-01-15", opinion_type="full_document",
            task="robustness", original_text_sha256=sha256_text("x"), modified_text="hello world", original_label=0,
            expected_label=0, perturbation_type="lexical_cross_class", perturbation_family="lexical", is_control=False,
            label_preserving=True, pair_id="p", generation_method="rule", generator_version="1", validation_status="candidate",
            license="CC-BY-4.0", split="test")


def test_valid_example():
    ChallengeExample(**BASE, changed_spans=[Span(field="modified_text", start=0, end=5, text="hello", role="inserted", provenance="r")])


def test_span_mismatch_rejected():
    with pytest.raises(ValidationError):
        ChallengeExample(**BASE, changed_spans=[Span(field="modified_text", start=0, end=5, text="world", role="inserted", provenance="r")])


def test_human_verified_requires_human_tier():
    with pytest.raises(ValidationError):
        ChallengeExample(**{**BASE, "human_verified": True})


def test_counterfactual_rules():
    cf = {**BASE, "task": "counterfactual", "label_preserving": False, "expected_label": 3, "id": "lextrust-scotus-cf-000001"}
    with pytest.raises(ValidationError):
        ChallengeExample(**cf)  # missing rationale
    ChallengeExample(**cf, counterfactual_rationale="the decisive question now concerns due process")
    with pytest.raises(ValidationError):
        ChallengeExample(**{**cf, "expected_label": 0}, counterfactual_rationale="r")


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        ChallengeExample(**BASE, unexpected=1)


def test_integrity_helpers():
    texts = ["A b c d e f g", "a  b c d e f g", "totally different text here now", "x"]
    assert I.exact_duplicate_groups(texts) == [[0, 1]]
    assert I.cross_split_violations([[0, 1]], ["train", "test", "test", "test"]) == [{"members": [0, 1], "splits": ["test", "train"]}]
    assert I.case_groups(["c1", None, "c1", float("nan")]) == [[0, 2]]
    tv = I.temporal_order_violations(["2000-01-01", "1990-01-01"], ["train", "test"])
    assert tv["violations"]
    assert "web_boilerplate" in I.quality_flags("Visiting the Court | Touring the Building")


def test_near_duplicates():
    base = " ".join(f"w{i}" for i in range(300))
    texts = [base, base + " extra", " ".join(f"z{i}" for i in range(300))]
    pairs = I.near_duplicate_pairs(texts, threshold=0.8)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
