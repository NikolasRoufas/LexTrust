"""Acquisition of the SCOTUS source corpus (LexGLUE) and its SCDB metadata."""

from __future__ import annotations

import hashlib
import io
import logging
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from lextrust.constants import (
    LEXGLUE_CONFIG,
    LEXGLUE_DATASET,
    LEXGLUE_REVISION,
    SCDB_CASE_CENTERED_DOCKET_URL,
    SCDB_CSV_NAME,
    SCDB_CSV_SHA256,
)

log = logging.getLogger(__name__)
SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MANUAL_SCDB = (
    "Could not download the SCDB automatically ({err}). Download 'SCDB_2026_01_caseCentered_Docket.csv.zip' from "
    "https://scdb.la.psu.edu/data/2026-release-01/ in a browser, unzip it, and place "
    "SCDB_2026_01_caseCentered_Docket.csv in {dir}. Its SHA-256 is verified on the next run."
)


def _fetch(url: str) -> bytes:
    """Fetch with the system curl when available (the SCDB site answers 403 to Python's urllib), else urllib."""
    curl = shutil.which("curl")
    if curl:
        r = subprocess.run([curl, "-fsSL", "--max-time", "300", url], capture_output=True, check=False)
        if r.returncode == 0:
            return r.stdout
        raise RuntimeError(f"curl exit {r.returncode}: {r.stderr.decode(errors='replace')[:200]}")
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URL)
        return r.read()


def download_scdb(raw_dir: Path, verify: bool = True) -> Path:
    """Download the SCDB 2026-01 case-centered, docket-organised CSV if absent.

    The SHA-256 of the extracted CSV is checked against the value pinned in
    :mod:`lextrust.constants`; a mismatch raises, because labels and dates would
    otherwise silently change between releases.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / SCDB_CSV_NAME
    if not out.exists():
        log.info("downloading SCDB from %s", SCDB_CASE_CENTERED_DOCKET_URL)
        try:
            data = _fetch(SCDB_CASE_CENTERED_DOCKET_URL)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(MANUAL_SCDB.format(err=e, dir=raw_dir)) from e
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            out.write_bytes(z.read(name))
    if verify:
        got = sha256_file(out)
        if got != SCDB_CSV_SHA256:
            raise RuntimeError(f"SCDB checksum mismatch: expected {SCDB_CSV_SHA256}, got {got}")
    return out


def load_scdb(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="latin-1", dtype=str, keep_default_na=False)


def load_lexglue_scotus(revision: str = LEXGLUE_REVISION) -> dict[str, dict[str, list]]:
    """Load LexGLUE-SCOTUS at a pinned Hub revision as plain python lists."""
    from datasets import load_dataset

    ds = load_dataset(LEXGLUE_DATASET, LEXGLUE_CONFIG, revision=revision)
    return {s: {"text": list(ds[s]["text"]), "label": list(ds[s]["label"])} for s in SPLITS}
