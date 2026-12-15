"""Load LexTrust configurations, either from a local build or from the Hugging Face Hub.

>>> from lextrust import load_benchmark
>>> rob = load_benchmark("scotus_robustness", split="test")              # local build (data/processed)
>>> rob = load_benchmark("scotus_robustness", split="test", source="hub")  # published release
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HUB_REPO = "kanekiii/lextrust"
CONFIGS = ("scotus", "scotus_robustness", "scotus_evidence", "scotus_temporal", "scotus_abstention")
ROBUSTNESS_TYPES = ("original", "lexical_cross_class", "lexical_same_class", "lexical_neutral", "lexical_cross_class_late",
                    "citation_cross_class", "citation_same_class", "citation_random", "syllabus_removal",
                    "tail_removal_control", "syllabus_only", "majority_only", "whitespace_normalisation",
                    "paragraph_number_removal")
YEAR_BINS = ((1992, 1999, "1992-1999"), (2000, 2008, "2000-2008"), (2009, 2017, "2009-2017"))
_PILOT_SPLIT = {"validation": "dev", "test": "test"}
DOC_COLUMNS = ["doc_id", "lexglue_split", "lexglue_index", "text", "label", "label_name", "scdb_case_id", "us_cite",
               "decision_date", "term", "alignment_method", "alignment_confidence", "label_matches_scdb",
               "segmentation_status", "has_syllabus", "quality_flags", "text_sha256", "source_url", "reference_url",
               "license"]


def _root(root: str | Path | None) -> Path:
    return Path(root) if root else Path(__file__).resolve().parents[2]


def year_bin(date: str | None) -> str | None:
    if not isinstance(date, str) or len(date) < 4:
        return None
    y = int(date[:4])
    return next((n for lo, hi, n in YEAR_BINS if lo <= y <= hi), None)


def build_config(config: str, split: str, root: str | Path | None = None, dataset: str = "release") -> pd.DataFrame:
    """Materialise one configuration/split from the local build.

    ``dataset="release"`` (default) reads the 0.1.0 release sets (data/processed/release_*.parquet);
    ``dataset="pilot"`` reads the frozen pilot sets they were derived from.
    """
    if dataset not in ("release", "pilot"):
        raise ValueError("dataset must be 'release' or 'pilot'")
    r = _root(root)
    if config in ("scotus", "scotus_temporal"):
        d = pd.read_parquet(r / "data/processed/scotus_documents.parquet", columns=DOC_COLUMNS)
        d = d[d.lexglue_split == split].reset_index(drop=True)
        segs = json.load(open(r / "data/processed/scotus_segments.json"))
        d["segments"] = [json.dumps(segs.get(i, {})) for i in d.doc_id]
        if config == "scotus_temporal":
            d["year_bin"] = [year_bin(x) for x in d.decision_date]
            d = d[["doc_id", "lexglue_split", "text", "label", "decision_date", "term", "year_bin", "scdb_case_id"]]
        return d
    if split not in _PILOT_SPLIT:
        raise ValueError(f"{config} has splits {tuple(_PILOT_SPLIT)}; got {split!r}")
    p = pd.read_parquet(r / f"data/processed/{dataset}_{_PILOT_SPLIT[split]}.parquet")
    p["split"] = split
    # review tier of each item: no item of this release was reviewed by a person or screened after generation
    p["review_status"] = ["human_verified" if h else "rule_derived" for h in p.human_verified]
    if config == "scotus_robustness":
        p = p[p.perturbation_type.isin(ROBUSTNESS_TYPES)]
    elif config == "scotus_evidence":
        p = p[p.perturbation_type == "silver_evidence"]
    elif config == "scotus_abstention":
        p = p[p.perturbation_type == "caption_only"]
    else:
        raise ValueError(f"unknown config {config!r}; available: {CONFIGS}")
    for c in ("expected_label", "distractor_label"):
        p[c] = p[c].astype("Int64")
    return p.reset_index(drop=True)


def load_benchmark(config: str = "scotus_robustness", split: str = "test", source: str = "local",
                   root: str | Path | None = None, revision: str | None = None) -> pd.DataFrame:
    """Return one LexTrust configuration as a pandas DataFrame.

    ``source='local'`` reads the files produced by ``lextrust build``; ``source='hub'`` downloads the published
    release (``kanekiii/lextrust``) with the ``datasets`` library. Note: the scotus_counterfactual configuration is
    not part of the pilot release (no human-validated counterfactuals exist yet).
    """
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}; available: {CONFIGS}")
    if source == "local":
        return build_config(config, split, root)
    if source == "hub":
        from datasets import load_dataset

        return load_dataset(HUB_REPO, config, split=split, revision=revision).to_pandas()
    raise ValueError("source must be 'local' or 'hub'")
