"""Build the aligned SCOTUS source-document table (``scotus_documents.parquet``).

Each LexGLUE-SCOTUS document becomes one :class:`SourceDocument`. Text is kept
byte-identical; LexTrust never rewrites source text in this table.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import pandas as pd

from lextrust.acquisition.scotus import SPLITS, download_scdb, load_lexglue_scotus, load_scdb
from lextrust.constants import (
    COURT,
    ISSUE_AREAS,
    JURISDICTION,
    LEXGLUE_DATASET,
    LEXGLUE_LICENSE,
    LEXGLUE_REVISION,
)
from lextrust.datasets.schema import SourceDocument, sha256_text
from lextrust.preprocessing.alignment import SCDBIndex
from lextrust.preprocessing.segment import segment_document

log = logging.getLogger(__name__)


def courtlistener_cite_url(us_cite: str | None) -> str | None:
    """CourtListener citation-redirect URL (``/c/U.S./<vol>/<page>/``) for a U.S. Reports cite."""
    if not us_cite:
        return None
    vol, _, page = us_cite.partition(" U.S. ")
    return f"https://www.courtlistener.com/c/U.S./{vol}/{page}/" if vol and page else None


def build_source_documents(raw_dir: Path, out_dir: Path, acquisition_date: str | None = None) -> pd.DataFrame:
    acquisition_date = acquisition_date or dt.date.today().isoformat()
    scdb = load_scdb(download_scdb(raw_dir))
    idx = SCDBIndex(scdb)
    data = load_lexglue_scotus()
    rows, segs = [], {}
    k = 0
    for split in SPLITS:
        for i, (text, label) in enumerate(zip(data[split]["text"], data[split]["label"])):
            doc_id = f"lextrust-scotus-doc-{k:05d}"
            k += 1
            al = idx.align(text)
            rec = idx.case_first.loc[al.case_id] if al.case_id else None
            ias = idx.case_issue_areas.get(al.case_id, set()) if al.case_id else set()
            sg = segment_document(text)
            segs[doc_id] = sg.to_dict()
            ia = int(rec.issueArea) - 1 if rec is not None and rec.issueArea else None
            dd = (
                pd.to_datetime(rec.dateDecision, format="%m/%d/%Y").date().isoformat()
                if rec is not None
                else None
            )
            doc = SourceDocument(
                doc_id=doc_id,
                lexglue_split=split,
                lexglue_index=i,
                text_sha256=sha256_text(text),
                n_chars=len(text),
                label=int(label),
                label_name=ISSUE_AREAS[int(label)],
                scdb_case_id=al.case_id,
                us_cite=(rec.usCite or None) if rec is not None else None,
                sct_cite=(rec.sctCite or None) if rec is not None else None,
                decision_date=dd,
                term=int(rec.term) if rec is not None else None,
                docket=(rec.docket or None) if rec is not None else None,
                case_name=(rec.caseName or None) if rec is not None else None,
                scdb_issue_area=ia,
                label_matches_scdb=(int(label) in ias) if ias else None,
                alignment_method=al.method,
                alignment_confidence=al.confidence,
                segmentation_status=sg.status,
                has_syllabus=sg.first("syllabus") is not None,
                source_url=f"https://huggingface.co/datasets/{LEXGLUE_DATASET}/tree/{LEXGLUE_REVISION}/scotus",
                reference_url=courtlistener_cite_url(rec.usCite if rec is not None else None),
                license=LEXGLUE_LICENSE,
                jurisdiction=JURISDICTION,
                court=COURT,
                acquisition_date=acquisition_date,
            )
            row = doc.model_dump()
            row["text"] = text
            rows.append(row)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "scotus_documents.parquet", index=False)
    with open(out_dir / "scotus_segments.json", "w") as f:
        json.dump(segs, f)
    return df
