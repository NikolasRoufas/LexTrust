"""Verify a local build against the published checksums (configs/release_checksums.json).

usage: python scripts/verify_build.py [--release_dir release/hf]
Run after ``lextrust build`` (and optionally ``python scripts/export_hf.py``). Exit code 0 when every file present
matches; missing files are listed. Data files depend only on the pinned LexGLUE revision, the SCDB 2026-01 CSV
and fixed seeds. The only exception is the ``acquisition_date`` column of ``scotus_documents.parquet``, which records
the download date; that file is therefore also checked by a content checksum that ignores this column.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--release_dir", default=str(ROOT / "release/hf"))
a = ap.parse_args()
ref = json.load(open(ROOT / "configs/release_checksums.json"))


VOLATILE = ["acquisition_date"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def content_sha(p: Path) -> str:
    """SHA-256 of the table without volatile columns, serialised as CSV."""
    df = pd.read_parquet(p).drop(columns=VOLATILE, errors="ignore")
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


rows = []
for base, group in ((ROOT, ref["build"]), (Path(a.release_dir), ref["release_parquet"])):
    for f, h in group.items():
        p = base / f
        status = "missing" if not p.exists() else ("ok" if sha(p) == h else "MISMATCH")
        if status == "MISMATCH" and f in ref.get("content", {}) and content_sha(p) == ref["content"][f]:
            status = "ok*"
        rows.append((status, str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)))
bad = sum(s == "MISMATCH" for s, _ in rows)
for status, f in rows:
    print(f"{status:9s} {f}")
n_ok = sum(s.startswith("ok") for s, _ in rows)
print(f"\n{n_ok} ok, {bad} mismatched, {sum(s == 'missing' for s, _ in rows)} missing")
if any(s == "ok*" for s, _ in rows):
    print("ok* = identical content; only the recorded download date (acquisition_date) differs")
sys.exit(1 if bad else 0)
