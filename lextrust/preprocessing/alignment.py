"""Deterministic alignment of LexGLUE-SCOTUS documents to SCDB case records.

LexGLUE-SCOTUS ships only ``text`` and ``label``. Every document begins with a
reporter header that contains some subset of: U.S. Reports citation, Supreme
Court Reporter (S. Ct.) citation, Lawyers' Edition (L. Ed.) citation, docket
number(s) and decision date. Formats differ across eras and sources:

* bound-volume style: ``502 U.S. 314`` / ``112 S.Ct. 719`` / ``116 L.Ed.2d 823``
  on the first lines, sometimes concatenated (``527 U.S. 581119 S.Ct. 2176``);
* S.Ct.-first style: ``127 S. Ct. 881 (2007)``;
* slip opinions: ``Cite as: 571 U. S. ____ (2013)`` with no page number.

Design (fixed after the first audit, see ``docs/alignment_changelog.md``):

1. Citations are read only from the *header zone* (first non-empty lines),
   never from the body, because opinions cite other cases.
2. Concatenated digit runs are resolved only against citations that exist in SCDB.
3. Docket numbers and decision dates found in the first 1,500 characters
   corroborate a citation match; together they identify slip opinions.
4. Ties are broken in favour of the official U.S. Reports citation.

Nothing here reads the document label.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd

HEADER_CHARS = 1500
HEADER_LINES = 5

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sept": 9,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

US_RE = re.compile(r"(\d{1,3})\s*U\.\s?S\.\s*(\d+)")
SCT_RE = re.compile(r"(\d{2,3})\s*S\.\s?Ct\.\s*(\d+)")
LED_RE = re.compile(r"(\d{1,3})\s*L\.\s?Ed\.\s?(2d)?\s*(\d+)")
DOCKET_RE = re.compile(r"\bNos?\.\s*([0-9A-Za-z\-–—,&\s]{1,80}?)(?:\.\s|\.$|\n|Argued|Decided|Supreme)")
DATE_RE = re.compile(r"(?:Decided|Argued and Decided|\[)\s*([A-Z][a-z]+)\.?\s+(\d{1,2}),\s*(\d{4})")


def norm_docket(d: str) -> str:
    """Normalise a docket number: unify dashes, drop spaces, upper-case, strip 'Orig.'."""
    d = re.sub(r"[–—]", "-", d).upper().replace(" ", "")
    return d.replace(",ORIG", "").replace("ORIG", "").strip(".,")


def header_zone(text: str, n_lines: int = HEADER_LINES) -> str:
    lines = [ln for ln in text[:HEADER_CHARS].split("\n") if ln.strip()]
    return "\n".join(lines[:n_lines])


@dataclass
class HeaderSignals:
    us: list[tuple[str, str]] = field(default_factory=list)
    sct: list[tuple[str, str]] = field(default_factory=list)
    led: list[tuple[str, str, str]] = field(default_factory=list)
    dockets: list[str] = field(default_factory=list)
    dates: list[_dt.date] = field(default_factory=list)


def extract_signals(text: str) -> HeaderSignals:
    """Citations from the header zone; dockets and dates from the first 1,500 characters."""
    hz = header_zone(text)
    h = text[:HEADER_CHARS]
    sig = HeaderSignals()
    sig.us = [(m.group(1), m.group(2)) for m in US_RE.finditer(hz)]
    sig.sct = [(m.group(1), m.group(2)) for m in SCT_RE.finditer(hz)]
    sig.led = [(m.group(1), m.group(2) or "", m.group(3)) for m in LED_RE.finditer(hz)]
    for m in DOCKET_RE.finditer(h):
        for part in re.split(r",|\band\b|&", m.group(1)):
            p = norm_docket(part)
            if re.fullmatch(r"\d{1,3}-\d{1,5}[A-Z]?|\d{1,5}[A-Z]?", p):
                sig.dockets.append(p)
    for m in DATE_RE.finditer(h):
        mon = _MONTHS.get(m.group(1).lower())
        if mon:
            try:
                sig.dates.append(_dt.date(int(m.group(3)), mon, int(m.group(2))))
            except ValueError:
                pass
    return sig


def resolve_digit_run(vol: str, run: str, known: set[str], fmt: str) -> list[str]:
    """Citations ``fmt.format(vol, run[:k])`` that exist in ``known`` (longest first)."""
    return [fmt.format(vol, run[:k]) for k in range(len(run), 0, -1) if fmt.format(vol, run[:k]) in known]


@dataclass
class Alignment:
    case_id: str | None
    method: str
    confidence: str  # high | medium | none | ambiguous
    signals_matched: list[str]
    candidates: list[str]


class SCDBIndex:
    """Lookup tables over an SCDB case-centered, docket-organised CSV (one row per docket)."""

    def __init__(self, scdb: pd.DataFrame):
        self.rows = scdb
        self.case_first = scdb.drop_duplicates("caseId").set_index("caseId", drop=False)
        self.case_issue_areas: dict[str, set[int]] = defaultdict(set)
        self.by_us: dict[str, set[str]] = defaultdict(set)
        self.by_sct: dict[str, set[str]] = defaultdict(set)
        self.by_led: dict[str, set[str]] = defaultdict(set)
        self.by_docket: dict[str, set[str]] = defaultdict(set)
        self.by_date: dict[_dt.date, set[str]] = defaultdict(set)
        for r in scdb.itertuples(index=False):
            cid = r.caseId
            if r.issueArea:
                self.case_issue_areas[cid].add(int(r.issueArea) - 1)
            if r.usCite:
                self.by_us[r.usCite.strip()].add(cid)
            if r.sctCite:
                self.by_sct[r.sctCite.strip()].add(cid)
            if r.ledCite:
                self.by_led[r.ledCite.strip()].add(cid)
                # SCDB occasionally writes '2d' for first-series L. Ed. cites; index both forms.
                self.by_led[r.ledCite.strip().replace(" 2d", "")].add(cid)
            if r.docket:
                self.by_docket[norm_docket(r.docket)].add(cid)
            self.by_date[pd.to_datetime(r.dateDecision, format="%m/%d/%Y").date()].add(cid)
        self.us_known, self.sct_known, self.led_known = set(self.by_us), set(self.by_sct), set(self.by_led)

    def align(self, text: str) -> Alignment:
        sig = extract_signals(text)
        votes: dict[str, set[str]] = defaultdict(set)
        for vol, run in sig.us:
            for c in resolve_digit_run(vol, run, self.us_known, "{} U.S. {}"):
                for cid in self.by_us[c]:
                    votes[cid].add("usCite")
        for vol, run in sig.sct:
            for c in resolve_digit_run(vol, run, self.sct_known, "{} S. Ct. {}"):
                for cid in self.by_sct[c]:
                    votes[cid].add("sctCite")
        for vol, ed2, run in sig.led:
            fmt = "{} L. Ed. 2d {}" if ed2 else "{} L. Ed. {}"
            for c in resolve_digit_run(vol, run, self.led_known, fmt):
                for cid in self.by_led[c]:
                    votes[cid].add("ledCite")
        cite_cands = set(votes)
        dock = set().union(*[self.by_docket.get(d, set()) for d in sig.dockets]) if sig.dockets else set()
        date = set().union(*[self.by_date.get(d, set()) for d in sig.dates]) if sig.dates else set()
        if not cite_cands:
            joint = dock & date
            if len(joint) == 1:
                cid = next(iter(joint))
                return Alignment(cid, "docket+dateDecision", "medium", ["docket", "dateDecision"], [cid])
            return Alignment(None, "none" if not joint else "tie", "none" if not joint else "ambiguous", [], sorted(joint)[:5])
        for cid in cite_cands:
            if cid in dock:
                votes[cid].add("docket")
            if cid in date:
                votes[cid].add("dateDecision")

        def key(c: str) -> tuple:
            return (-len(votes[c]), "usCite" not in votes[c], c)

        scored = sorted(cite_cands, key=key)
        best = scored[0]
        ties = [c for c in scored if key(c)[:2] == key(best)[:2]]
        if len(ties) > 1:
            return Alignment(None, "tie", "ambiguous", sorted(votes[best]), ties)
        conf = "high" if len(votes[best]) >= 2 else "medium"
        return Alignment(best, "+".join(sorted(votes[best])), conf, sorted(votes[best]), scored[:5])


def confidence_counts(aligns: list[Alignment]) -> dict[str, int]:
    return dict(Counter(a.confidence for a in aligns))
