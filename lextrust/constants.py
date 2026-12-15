"""Pinned identifiers and label definitions used across LexTrust.

Issue-area names follow the Supreme Court Database (SCDB) codebook variable
``issueArea`` (values 1-14). LexGLUE-SCOTUS stores ``issueArea - 1`` and has no
example of issue area 14 ("Private Action"), so it uses 13 classes.
"""

from __future__ import annotations

SCHEMA_VERSION = "1.0.0"
SCHEMA_VERSION_RELEASE = "1.1.0"   # adds span role "inserted_synthetic"; release 0.1.0 rows
BENCHMARK_VERSION = "0.1.0"

LEXGLUE_DATASET = "coastalcph/lex_glue"
LEXGLUE_CONFIG = "scotus"
LEXGLUE_REVISION = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"
LEXGLUE_LICENSE = "CC-BY-4.0"

SCDB_RELEASE = "SCDB_2026_01"
SCDB_CASE_CENTERED_DOCKET_URL = (
    "https://scdb.la.psu.edu/?jet_download=1b908bd1a2af99429c8075f022a612c40c2eaafd"
)
SCDB_CSV_NAME = "SCDB_2026_01_caseCentered_Docket.csv"
SCDB_CSV_SHA256 = "973d8c6752dd3fd6cfdc430731ded419836a0caa9fa13d3f2c7761cdd911bb1b"
SCDB_CITATION = (
    "Harold J. Spaeth, Lee Epstein, Michael J. Nelson, Andrew D. Martin, Jeffrey A. Segal, "
    "Theodore J. Ruger, and Sara C. Benesh. 2026. Supreme Court Database, Version 2026 "
    "Release 01. URL: https://scdb.psu.edu"
)

ISSUE_AREAS: dict[int, str] = {
    0: "Criminal Procedure",
    1: "Civil Rights",
    2: "First Amendment",
    3: "Due Process",
    4: "Privacy",
    5: "Attorneys",
    6: "Unions",
    7: "Economic Activity",
    8: "Judicial Power",
    9: "Federalism",
    10: "Interstate Relations",
    11: "Federal Taxation",
    12: "Miscellaneous",
}
NUM_LABELS = len(ISSUE_AREAS)
LABEL_NAMES = [ISSUE_AREAS[i] for i in range(NUM_LABELS)]

JURISDICTION = "United States"
COURT = "Supreme Court of the United States"
