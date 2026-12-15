"""Heuristic segmentation of SCOTUS documents into structural parts.

Parts: ``header`` (reporter citations, caption, docket, dates, counsel),
``syllabus`` (Reporter of Decisions' headnote; not part of any opinion),
``majority`` (opinion of the Court, plurality/announcing opinion, or per curiam),
``concurrence``, ``dissent`` and ``other`` (e.g. opinions concurring in part and
dissenting in part, appendices).

The segmentation is rule-based, deterministic and label-blind. Each result
carries ``status``: ``ok`` when the majority opinion start was found,
``no_majority_marker`` otherwise (the whole body is then left as ``unknown``).
It is a candidate structure, not an expert annotation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_JUSTICE = r"(?:Mr\.\s+)?(?:Chief\s+)?(?:Justice|JUSTICE|CHIEF JUSTICE)\s+[A-Z][A-Za-z'\-]+"

SYLLABUS_RE = re.compile(r"\n\s*Syllabus\s*\n")
MAJORITY_RES = [
    re.compile(rf"(?m)^\s*\d*\s*{_JUSTICE}[^\n]{{0,250}}?delivered the opinion of the Court"),
    re.compile(rf"(?m)^\s*\d*\s*{_JUSTICE}[^\n]{{0,250}}?announced the judgment of the Court"),
    re.compile(r"(?m)^\s*\d*\s*(?:PER CURIAM|Per Curiam)\.?\s*$"),
    re.compile(r"(?m)^\s*(?:Opinion of the Court|OPINION OF THE COURT)\s*$"),
]
SEPARATE_RE = re.compile(
    rf"(?m)^\s*\d*\s*(?P<who>{_JUSTICE}(?:[^\n]{{0,160}}?))"
    r"(?P<kind>concurring in part and dissenting in part|dissenting in part|concurring in the judgment"
    r"|concurring|dissenting)[^\n]{0,80}$"
)
HELD_RE = re.compile(r"\bHeld:")


@dataclass
class Segment:
    kind: str
    start: int
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Segmentation:
    status: str
    segments: list[Segment]

    def first(self, kind: str) -> Segment | None:
        for s in self.segments:
            if s.kind == kind:
                return s
        return None

    def spans(self, kind: str) -> list[tuple[int, int]]:
        return [(s.start, s.end) for s in self.segments if s.kind == kind]

    def to_dict(self) -> dict:
        return {"status": self.status, "segments": [s.to_dict() for s in self.segments]}


def _separate_kind(k: str) -> str:
    if k == "dissenting":
        return "dissent"
    if k in ("concurring", "concurring in the judgment"):
        return "concurrence"
    return "other"


def segment_document(text: str) -> Segmentation:
    """Split ``text`` into structural segments with character offsets (end exclusive)."""
    n = len(text)
    maj_start = None
    for rx in MAJORITY_RES:
        m = rx.search(text)
        if m and (maj_start is None or m.start() < maj_start):
            maj_start = m.start()
    syl = SYLLABUS_RE.search(text)
    syl_start = syl.start() if syl and (maj_start is None or syl.start() < maj_start) else None
    if syl_start is None and maj_start is not None:
        # Some sources omit the "Syllabus" heading but keep a "Held:" headnote.
        h = HELD_RE.search(text, 0, maj_start)
        if h:
            # syllabus begins at the paragraph containing the first sentence after the caption
            para = text.rfind("\n\n", 0, h.start())
            syl_start = para + 1 if para > 0 else None
    segs: list[Segment] = []
    if maj_start is None:
        end_hdr = syl_start if syl_start is not None else min(n, 400)
        segs.append(Segment("header", 0, end_hdr))
        if syl_start is not None:
            segs.append(Segment("syllabus", syl_start, n))
        else:
            segs.append(Segment("unknown", end_hdr, n))
        return Segmentation("no_majority_marker", segs)
    hdr_end = syl_start if syl_start is not None else maj_start
    segs.append(Segment("header", 0, hdr_end))
    if syl_start is not None:
        segs.append(Segment("syllabus", syl_start, maj_start))
    seps = [m for m in SEPARATE_RE.finditer(text, maj_start + 1) if len(m.group(0)) < 260]
    cur_kind, cur_start = "majority", maj_start
    for m in seps:
        if m.start() <= cur_start:
            continue
        segs.append(Segment(cur_kind, cur_start, m.start()))
        cur_kind, cur_start = _separate_kind(m.group("kind")), m.start()
    segs.append(Segment(cur_kind, cur_start, n))
    return Segmentation("ok", [s for s in segs if s.end > s.start])


# ---------------------------------------------------------------------------------------------------------
# v2 segmentation (release 0.1.0). segment_document() above is unchanged so the frozen pilot rebuilds
# byte-identically. v2 additionally recognises separate-opinion headings of the forms "Souter, J., concurring",
# "Scalia, J., concurring in judgment", "Opinion of O'Connor, J." and "THOMAS, J., dissenting", which v1 left
# inside the majority opinion, and records non-substantive blocks (caption, publication notice) at the start of
# the body so that edits can avoid them.
# ---------------------------------------------------------------------------------------------------------
_SHORT_J = r"[A-Z][A-Za-z'\-]+(?:,\s*C\.\s*J\.|,\s*J{1,2}\.)"
SEPARATE_RE_V2 = re.compile(
    rf"(?m)^\s*\d*\s*(?:(?P<who>{_JUSTICE}[^\n]{{0,160}}?|{_SHORT_J}[^\n]{{0,80}}?)"
    r"(?P<kind>concurring in part and dissenting in part|dissenting in part|concurring in the judgment"
    r"|concurring in judgment|concurring|dissenting)[^\n]{0,80}$"
    rf"|(?P<opinion_of>Opinion of {_SHORT_J}[^\n]{{0,40}})$)"
)
NOTICE_RE = re.compile(r"NOTICE:|subject to formal revision|preliminary print|Reporter of Decisions"
                       r"|The syllabus constitutes no part of the opinion")
CAPTION_LINE_RE = re.compile(r"^\s*(?:Cite as:|Per Curiam\s*$|PER CURIAM|SUPREME COURT OF THE UNITED STATES"
                             r"|ON (?:PETITION FOR )?WRITS? OF|No(?:s)?\.\s|_{3,}|\[[A-Z][a-z]+ \d{1,2}, \d{4}\]"
                             r"|Opinion of the Court\s*$|Syllabus\s*$|\*\s*$|\d{1,3}\s*$)")


def _separate_kind_v2(m: re.Match) -> str:
    if m.group("opinion_of"):
        return "other"
    k = m.group("kind")
    if k == "dissenting":
        return "dissent"
    if k in ("concurring", "concurring in the judgment", "concurring in judgment"):
        return "concurrence"
    return "other"


def segment_document_v2(text: str) -> Segmentation:
    """v1 segmentation with the broader separate-opinion patterns of SEPARATE_RE_V2."""
    v1 = segment_document(text)
    if v1.status != "ok":
        return v1
    maj = v1.first("majority")
    segs = [s for s in v1.segments if s.kind in ("header", "syllabus")]
    seps = [m for m in SEPARATE_RE_V2.finditer(text, maj.start + 1) if len(m.group(0)) < 260]
    cur_kind, cur_start = "majority", maj.start
    for m in seps:
        if m.start() <= cur_start:
            continue
        segs.append(Segment(cur_kind, cur_start, m.start()))
        cur_kind, cur_start = _separate_kind_v2(m), m.start()
    segs.append(Segment(cur_kind, cur_start, len(text)))
    return Segmentation("ok", [s for s in segs if s.end > s.start])


def is_non_substantive_line(line: str) -> bool:
    """Caption, reporter furniture, notice, page or paragraph numbers, or an all-caps line."""
    s = line.strip()
    if not s:
        return True
    if CAPTION_LINE_RE.match(s) or NOTICE_RE.search(s):
        return True
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.8
