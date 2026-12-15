"""Versioned, strict schemas for LexTrust records (Pydantic v2).

Two record types:

* :class:`SourceDocument` -- an authentic document from LexGLUE-SCOTUS aligned
  to SCDB metadata. Text is never modified.
* :class:`ChallengeExample` -- a derived evaluation item (perturbation, control,
  counterfactual candidate, structural probe, abstention probe). Every example
  points back to exactly one source document.

Annotation tiers (``validation_status``) separate automatically generated
candidates from automatically validated, human-annotated and adjudicated gold
items. ``human_verified`` may be ``True`` only for the last two tiers.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lextrust.constants import NUM_LABELS, SCHEMA_VERSION

Split = Literal["train", "validation", "test"]
ValidationStatus = Literal[
    "candidate",            # automatically generated, not validated
    "auto_validated",       # passed automated checks (rules / NLI / LLM judge)
    "auto_rejected",        # failed automated checks; kept for transparency, excluded from scoring
    "human_annotated",      # at least one qualified human annotation
    "adjudicated_gold",     # two independent annotators + adjudication
]
EvidenceRole = Literal[
    "decisive_reasoning", "supporting_context", "irrelevant_context",
    "procedural_background", "distractor",
]
OpinionType = Literal["full_document", "majority", "syllabus", "header", "mixed"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, frozen=False)


class Span(_Strict):
    """Character span ``[start, end)`` into a named text field."""

    field: Literal["original_text", "modified_text"]
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    role: EvidenceRole | Literal["inserted", "inserted_synthetic", "deleted", "replaced", "moved"] | None = None
    provenance: str

    @model_validator(mode="after")
    def _order(self) -> Span:
        if self.end < self.start:
            raise ValueError(f"span end {self.end} < start {self.start}")
        if len(self.text) != self.end - self.start:
            raise ValueError("span text length does not match offsets")
        return self


class ProvenanceEntry(_Strict):
    step: str
    method: str
    version: str
    detail: str | None = None


class SourceDocument(_Strict):
    schema_version: str = SCHEMA_VERSION
    doc_id: str = Field(pattern=r"^lextrust-scotus-doc-\d{5}$")
    lexglue_split: Split
    lexglue_index: int = Field(ge=0)
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    n_chars: int = Field(ge=1)
    label: int = Field(ge=0, lt=NUM_LABELS)
    label_name: str
    scdb_case_id: str | None
    us_cite: str | None
    sct_cite: str | None
    decision_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    term: int | None
    docket: str | None
    case_name: str | None
    scdb_issue_area: int | None
    label_matches_scdb: bool | None
    alignment_method: str
    alignment_confidence: Literal["high", "medium", "none", "ambiguous"]
    segmentation_status: str
    has_syllabus: bool
    source_url: str
    reference_url: str | None
    license: str
    jurisdiction: str
    court: str
    acquisition_date: str


class ChallengeExample(_Strict):
    schema_version: str = SCHEMA_VERSION
    id: str = Field(pattern=r"^lextrust-scotus-[a-z0-9_]+-\d{6}$")
    source_document_id: str = Field(pattern=r"^lextrust-scotus-doc-\d{5}$")
    scdb_case_id: str | None
    source_url: str
    jurisdiction: str
    court: str
    decision_date: str | None
    opinion_type: OpinionType
    task: Literal["robustness", "counterfactual", "evidence", "structure", "abstention", "temporal"]
    original_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    modified_text: str
    original_label: int = Field(ge=0, lt=NUM_LABELS)
    expected_label: int | None = Field(default=None, ge=0, lt=NUM_LABELS)
    distractor_label: int | None = Field(default=None, ge=0, lt=NUM_LABELS)
    perturbation_type: str
    perturbation_family: str
    is_control: bool
    label_preserving: bool | None
    evidence_spans: list[Span] = Field(default_factory=list)
    changed_spans: list[Span] = Field(default_factory=list)
    matched_control_ids: list[str] = Field(default_factory=list)
    pair_id: str
    generation_method: str
    generator_version: str
    validation_status: ValidationStatus
    validation_notes: list[str] = Field(default_factory=list)
    human_verified: bool = False
    annotation_provenance: list[ProvenanceEntry] = Field(default_factory=list)
    counterfactual_rationale: str | None = None
    license: str
    split: Split

    @field_validator("modified_text")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("modified_text is empty")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> ChallengeExample:
        if self.human_verified and self.validation_status not in ("human_annotated", "adjudicated_gold"):
            raise ValueError("human_verified=True requires a human validation tier")
        if self.task == "counterfactual":
            if self.label_preserving is not False:
                raise ValueError("counterfactual examples must have label_preserving=False")
            if self.expected_label is None or self.expected_label == self.original_label:
                raise ValueError("counterfactual expected_label must differ from original_label")
            if not self.counterfactual_rationale:
                raise ValueError("counterfactual examples need a rationale")
        if self.label_preserving is True and self.expected_label not in (None, self.original_label):
            raise ValueError("label-preserving example must keep the original label")
        for s in self.changed_spans + self.evidence_spans:
            if s.field == "modified_text":
                if s.end > len(self.modified_text) or self.modified_text[s.start:s.end] != s.text:
                    raise ValueError(f"span {s.start}-{s.end} does not match modified_text")
        return self
