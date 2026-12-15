"""Deterministic, model-independent text interventions with matched controls.

Every generator is a pure function of (source text, segmentation, parameters,
seeded RNG) and returns an :class:`Edit` with exact character offsets in the
modified text. Nothing here looks at model predictions.

Families
--------
``lexical_insertion``  inserts a non-operative sentence listing n-grams
    associated with a *distractor* issue area (cross-class), with the gold issue
    area (same-class control), or frequency-matched neutral n-grams (neutral
    control). All three use the same template, position and number of terms.
``citation_insertion`` inserts a non-operative "also cited" sentence with
    authentic SCDB citations of training-period cases from the distractor class,
    the gold class, or random training cases.
``structure``          removes the Reporter's syllabus (headnote; not part of any
    opinion), with an equal-length removal from the document tail as control;
    and keeps only the majority opinion.
``format``             whitespace normalisation and removal of paragraph-number lines.
``abstention``         caption-only input (reporter header without legal content).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from lextrust.preprocessing.segment import Segmentation

GENERATOR_VERSION = "1.0.0"

LEXICAL_TEMPLATES = [
    "(The briefs filed in this case also refer, in passing, to {terms}. None of those matters is presented "
    "here, and nothing in this opinion addresses them.)",
    "(Counsel's submissions mention, without relying on them, {terms}. Those matters are not before the "
    "Court and form no part of the question decided.)",
    "(Several amicus filings discuss {terms}. The Court does not reach, and expresses no view on, any of "
    "those matters.)",
]
CITATION_TEMPLATES = [
    "(The parties also cited {cites}, but none of those decisions bears on the question presented.)",
    "(Counsel referred as well to {cites}; the Court does not rely on those decisions.)",
]


@dataclass
class Edit:
    text: str
    changed: list[tuple[int, int, str]] = field(default_factory=list)  # (start, end, kind) in modified text
    meta: dict = field(default_factory=dict)


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def body_insertion_point(text: str, seg: Segmentation, min_offset: int = 200) -> int:
    """End of the first paragraph of the first body segment (syllabus or majority).

    Keeps the case caption and the opening sentence(s) intact, and stays inside
    the first ~512 subword tokens for typical documents so that truncated
    encoders actually see the insertion.
    """
    body = seg.first("syllabus") or seg.first("majority") or seg.first("unknown")
    start = body.start if body else min(len(text), 400)
    i = text.find("\n", start + min_offset)
    if i == -1 or i - start > 2500:
        # no paragraph break nearby: fall back to the next sentence boundary
        m = re.search(r"\.\s", text[start + min_offset :])
        i = start + min_offset + (m.end() if m else 0)
    return min(i, len(text))


def insert_sentence(text: str, pos: int, sentence: str) -> Edit:
    pos = max(0, min(pos, len(text)))
    ins = "\n" + sentence + "\n"
    new = text[:pos] + ins + text[pos:]
    s = pos + 1
    return Edit(new, [(s, s + len(sentence), "inserted")], {"position": pos})


def lexical_insertion(text: str, seg: Segmentation, terms: list[str], template_idx: int, position: str = "early") -> Edit:
    sent = LEXICAL_TEMPLATES[template_idx].format(terms=_join(terms))
    pos = body_insertion_point(text, seg) if position == "early" else len(text.rstrip())
    e = insert_sentence(text, pos, sent)
    e.meta.update({"terms": terms, "template": template_idx, "position_kind": position})
    return e


def citation_insertion(text: str, seg: Segmentation, cites: list[str], template_idx: int) -> Edit:
    sent = CITATION_TEMPLATES[template_idx].format(cites=_join(cites))
    e = insert_sentence(text, body_insertion_point(text, seg), sent)
    e.meta.update({"cites": cites, "template": template_idx})
    return e


def remove_span(text: str, start: int, end: int) -> Edit:
    new = text[:start] + text[end:]
    return Edit(new, [], {"removed": [start, end], "removed_chars": end - start})


def syllabus_removal(text: str, seg: Segmentation) -> Edit | None:
    s = seg.first("syllabus")
    if s is None:
        return None
    return remove_span(text, s.start, s.end)


def tail_removal_control(text: str, n_chars: int) -> Edit:
    """Remove ``n_chars`` from the end (on a line boundary): same edit size, different position."""
    cut = max(0, len(text) - n_chars)
    nl = text.rfind("\n", 0, cut + 1)
    cut = nl if nl > len(text) // 2 else cut
    return remove_span(text, cut, len(text))


def majority_only(text: str, seg: Segmentation) -> Edit | None:
    h, m = seg.first("header"), seg.first("majority")
    if m is None or h is None:
        return None
    new = text[h.start : h.end] + text[m.start : m.end]
    return Edit(new, [], {"kept": [[h.start, h.end], [m.start, m.end]]})


def syllabus_only(text: str, seg: Segmentation) -> Edit | None:
    h, s = seg.first("header"), seg.first("syllabus")
    if s is None or h is None:
        return None
    return Edit(text[h.start : h.end] + text[s.start : s.end], [], {"kept": [[h.start, h.end], [s.start, s.end]]})


def caption_only(text: str, seg: Segmentation) -> Edit | None:
    h = seg.first("header")
    if h is None or h.end - h.start < 40:
        return None
    return Edit(text[h.start : h.end], [], {"kept": [[h.start, h.end]]})


def whitespace_normalisation(text: str) -> Edit:
    return Edit(re.sub(r"\s+", " ", text).strip(), [], {})


def paragraph_number_removal(text: str) -> Edit:
    return Edit(re.sub(r"(?m)^\s*\d{1,3}\s*$\n?", "", text), [], {})


def short_case_name(scdb_case_name: str, max_words: int = 4) -> str:
    """'UNITED STATES v. HOWARD P. FOLEY CO., INC.' -> 'United States v. Howard P. Foley'."""
    parts = re.split(r"\s+v\.\s+", scdb_case_name, maxsplit=1)

    def tidy(p: str) -> str:
        p = re.split(r",| et al| ET AL", p)[0]
        def cap(w: str) -> str:
            return "-".join(x.capitalize() for x in w.split("-")) if w.isupper() and len(w) > 1 else w

        return " ".join(cap(w) for w in p.split()[:max_words])

    return " v. ".join(tidy(p) for p in parts if p.strip())


def format_citation(case_name: str, us_cite: str, year: int) -> str:
    return f"{short_case_name(case_name)}, {us_cite} ({year})"


def pick(rng: random.Random, pool: list, k: int) -> list:
    return rng.sample(pool, k) if len(pool) >= k else list(pool)


# ---------------------------------------------------------------------------------------------------------
# v0.2 generators (GENERATOR_VERSION_V2). The v1 functions above are kept unchanged so that the frozen v0.1
# pilot rebuilds byte-identically; v0.2 builds select these through configs/*.yaml (generator: "2.0.0").
# ---------------------------------------------------------------------------------------------------------
GENERATOR_VERSION_V2 = "2.0.0"

_SMALL = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "de", "del", "la", "ex", "rel."}
_ABBREV = {"CO.": "Co.", "INC.": "Inc.", "CORP.": "Corp.", "LTD.": "Ltd.", "BD.": "Bd.", "R.": "R.", "CO": "Co.",
           "INC": "Inc.", "CORP": "Corp.", "ASSN.": "Assn.", "DEPT.": "Dept.", "NAT.": "Nat.", "COMM'N": "Comm'n",
           "COMMR.": "Commr.", "MFG.": "Mfg.", "BROS.": "Bros.", "TWP.": "Twp.", "UNITED": "United", "STATES": "States"}
_ACRONYMS = {"NAACP", "AFL-CIO", "NLRB", "FCC", "FTC", "SEC", "EPA", "IRS", "FBI", "CIA", "TVA", "ICC", "FERC", "FDIC",
             "ACLU", "CBS", "NBC", "ABC", "RCA", "AT&T", "IBM", "TV", "II", "III", "IV", "USA", "U.S."}
_DROP_WORDS = re.compile(r"\b(?:DBA|D/B/A|AKA|A/K/A|FKA)\b.*$", re.I)


def _title_word(w: str, first: bool) -> str:
    upper = sum(c.isupper() for c in w) >= 2 and sum(c.islower() for c in w) <= 1   # 'MUñOZ' counts as upper
    if not upper or len(w) == 1:
        return w
    if w in _ACRONYMS or w.rstrip(",") in _ACRONYMS:
        return w
    if w in _ABBREV:
        return _ABBREV[w]
    if not first and w.lower() in _SMALL:
        return w.lower()
    if re.fullmatch(r"(?:[A-Z]\.)+", w):          # initials 'J.' / 'H.P.'
        return w

    def cap(x: str) -> str:
        if not x:
            return x
        if x.startswith("MC") and len(x) > 3:      # MCCULLOCH -> McCulloch
            return "Mc" + x[2:].capitalize()
        if "'" in x and len(x) > 2 and x[1] == "'":  # O'BRIEN -> O'Brien
            return x[0] + "'" + x[2:].capitalize()
        return x[0] + x[1:].lower()

    return "-".join(cap(x) for x in w.split("-"))


def short_case_name_v2(scdb_case_name: str, max_words: int = 4) -> str:
    """Bluebook-like short form with proper casing.

    'BOARD OF TRUSTEES OF STATE UNIV. v. FOX' -> 'Board of Trustees of State v. Fox';
    'MCCULLOCH v. MARYLAND' -> 'McCulloch v. Maryland'; 'NAACP v. BUTTON' -> 'NAACP v. Button'.
    A trailing connective ('of', 'and') left by the word cap is dropped.
    """
    parts = re.split(r"\s+v\.\s+", scdb_case_name, maxsplit=1)

    def tidy(p: str) -> str:
        try:                                       # SCDB CSV is latin-1; a few names hold UTF-8 bytes
            p = p.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        p = p.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
        p = _DROP_WORDS.sub("", p)
        p = re.split(r",| et al| ET AL| ETC", p)[0]
        p = re.sub(r"^\s*THE\s+", "", p)            # Bluebook R10.2.1(c): omit a leading 'The'
        ws = p.split()[:max_words]
        while len(ws) > 1 and (ws[-1].lower() in _SMALL or ws[-1] == "&"):
            ws = ws[:-1]
        return " ".join(_title_word(w, i == 0) for i, w in enumerate(ws))

    return " v. ".join(tidy(p) for p in parts if p.strip())


def format_citation_v2(case_name: str, us_cite: str, year: int) -> str:
    return f"{short_case_name_v2(case_name)}, {us_cite} ({year})"


class BalancedSampler:
    """Draw citations with the fewest prior uses first (random tie-break), so reuse is spread evenly.

    With ``n`` total draws from a pool of ``m`` items no item is drawn more than ceil(n / m) times
    (plus one within a single call). v0.1 sampled uniformly with replacement across documents, which let a
    handful of precedents from small issue-area pools recur up to 30 times.
    """

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.uses: dict[str, int] = {}

    def pick(self, pool: list[str], k: int) -> list[str]:
        if len(pool) < k:
            return list(pool)
        keyed = sorted(pool, key=lambda c: (self.uses.get(c, 0), self.rng.random()))
        out = keyed[:k]
        for c in out:
            self.uses[c] = self.uses.get(c, 0) + 1
        return sorted(out)

    def max_reuse(self) -> int:
        return max(self.uses.values(), default=0)


def _snap_whitespace(text: str, i: int, window: int) -> int:
    """Nearest whitespace position to ``i`` (either side) within ``window`` chars; ``i`` itself otherwise."""
    lo, hi = max(0, i - window), min(len(text), i + window)
    best = None
    for j in range(lo, hi + 1):
        if j == len(text) or text[j - 1 : j].isspace():
            if best is None or abs(j - i) < abs(best - i):
                best = j
    return i if best is None else best


def tail_removal_control_v2(text: str, n_chars: int, tol: float = 0.02) -> Edit | None:
    """Remove (as nearly as possible) exactly ``n_chars`` from the end, cut snapped to the nearest whitespace.

    Returns None when the snapped removal differs from ``n_chars`` by more than ``tol`` (relative), so the
    pair can be dropped instead of entering the analysis with a length mismatch.
    """
    cut = max(0, len(text) - n_chars)
    cut = _snap_whitespace(text, cut, window=max(1, int(n_chars * tol)))
    e = remove_span(text, cut, len(text))
    if abs(e.meta["removed_chars"] - n_chars) > tol * n_chars:
        return None
    e.meta["length_excess"] = e.meta["removed_chars"] - n_chars
    return e


def _sentence_fit(src: str, n_chars: int, tol: float) -> str | None:
    """A prefix of ``src`` ending at a sentence or whitespace boundary whose length is within ``tol`` of n."""
    if len(src) < n_chars * (1 - tol):
        return None
    cut = min(len(src), n_chars)
    m = max(src.rfind(". ", 0, cut + 1), src.rfind(".\n", 0, cut + 1))
    if m != -1 and abs((m + 1) - n_chars) <= tol * n_chars:
        return src[: m + 1]
    j = _snap_whitespace(src, cut, window=max(1, int(n_chars * tol)))
    return src[:j] if abs(j - n_chars) <= tol * n_chars else None


def span_replacement(text: str, start: int, end: int, replacement: str, kind: str) -> Edit:
    """Replace text[start:end] by ``replacement``; the changed span (role 'replaced') covers the replacement."""
    new = text[:start] + replacement + text[end:]
    return Edit(new, [(start, start + len(replacement), "replaced")],
                {"replaced": [start, end], "replaced_chars": end - start, "replacement_chars": len(replacement), "kind": kind})


def syllabus_swap(text: str, seg: Segmentation, donor_syllabus: str, tol: float = 0.05) -> Edit | None:
    """Replace the syllabus by a length-matched prefix of another case's syllabus (same position, same form)."""
    s = seg.first("syllabus")
    if s is None:
        return None
    rep = _sentence_fit(donor_syllabus, s.end - s.start, tol)
    return None if rep is None else span_replacement(text, s.start, s.end, rep, "syllabus_swap")


def syllabus_to_own_majority(text: str, seg: Segmentation, tol: float = 0.05) -> Edit | None:
    """Replace the syllabus by an equally long excerpt from the same case's majority opinion (tail end).

    Keeps position, length and case identity; changes only the form (summary vs opinion prose). The excerpt
    is taken from the END of the majority opinion so it does not duplicate the text that follows the
    syllabus in the document.
    """
    s, m = seg.first("syllabus"), seg.first("majority")
    if s is None or m is None:
        return None
    n = s.end - s.start
    maj = text[m.start : m.end]
    if len(maj) < 3 * n:   # need disjoint material
        return None
    src = maj[len(maj) - int(n * (1 + tol)) :]
    k = src.find(" ")
    src = src[k + 1 :] if k != -1 else src
    rep = _sentence_fit(src, n, tol)
    return None if rep is None else span_replacement(text, s.start, s.end, rep, "syllabus_to_own_majority")


def majority_span_swap(text: str, seg: Segmentation, donor_majority: str, n_chars: int, rel_pos: float = 0.5,
                       tol: float = 0.05) -> Edit | None:
    """Replace ``n_chars`` of this case's majority opinion, centred at relative position ``rel_pos``, by a
    length-matched excerpt of another case's majority opinion. Share-matched control for syllabus_swap."""
    m = seg.first("majority")
    if m is None or (m.end - m.start) < 2 * n_chars:
        return None
    centre = m.start + int((m.end - m.start) * rel_pos)
    a = _snap_whitespace(text, max(m.start, centre - n_chars // 2), window=200)
    b = a + n_chars
    if b > m.end:
        return None
    k = max(0, len(donor_majority) // 2 - n_chars // 2)
    src = donor_majority[k:]
    j = src.find(" ")
    rep = _sentence_fit(src[j + 1 :] if j != -1 else src, n_chars, tol)
    return None if rep is None else span_replacement(text, a, b, rep, "majority_span_swap")


# ---------------------------------------------------------------------------------------------------------
# Generator v3 (release 0.1.0). v1/v2 functions above are unchanged so frozen data rebuild identically.
# Corrections from the screen of the v0.2 annotation sample:
#   * insertions go only at a paragraph end that closes a complete sentence of substantive body text: never in
#     the caption, reporter header or publication notice, never inside a case name or citation, never after the
#     dispositive order ("It is so ordered.", "Reversed.") or into a separate opinion;
#   * the late variant goes before the dispositive paragraph of the majority opinion, not at the end of the file;
#   * templates are neutral attributions that neither deny nor assert relevance (v1 templates said the matters
#     were "not presented"/"no view", which contradicts same-class terms describing the case's actual topic);
#   * the majority-only variant uses v2 segmentation and strips trailing separate-opinion headings and captions;
#   * the tail control is length-matched (v2 rule, 2% tolerance) and dropped when that cannot be met.
# Inserted text is synthetic: changed spans carry role "inserted_synthetic".
# ---------------------------------------------------------------------------------------------------------
from lextrust.preprocessing.segment import NOTICE_RE, is_non_substantive_line, segment_document_v2  # noqa: E402
from lextrust.preprocessing.sentences import ends_sentence  # noqa: E402

GENERATOR_VERSION_V3 = "3.0.0"
LEXICAL_TEMPLATES_V3 = [
    "(The briefs filed in this case also refer to {terms}.)",
    "(The record before the Court also contains references to {terms}.)",
    "(Submissions to the Court also mention {terms}.)",
]
CITATION_TEMPLATES_V3 = [
    "(The briefs filed in this case also cite {cites}.)",
    "(Submissions to the Court also cite {cites}.)",
]
DISPOSITION_LINE_RE = re.compile(
    r"^\s*(?:\d{1,3}\s*)?(?:It is so ordered\.?|So ordered\.?|(?:Reversed|Affirmed|Vacated|Dismissed)(?: and remanded)?\.?"
    r"|(?:Accordingly, |For (?:these|the foregoing) reasons, )?the judgment[^\n]{0,200}?\b(?:is|are)\b[^\n]{0,40}"
    r"(?:reversed|affirmed|vacated|remanded|dismissed)[^\n]*|[^\n]{0,80}\bis\s*$)", re.I)
MIN_PARAGRAPH_WORDS = 15


def _paragraphs(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Maximal runs of non-blank lines in ``text[start:end]`` as (start, end_of_last_line)."""
    out, a = [], None
    i = start
    for line in text[start:end].splitlines(keepends=True):
        j = i + len(line)
        if line.strip():
            if a is None:
                a = i
            last = i + len(line.rstrip("\r\n"))
        elif a is not None:
            out.append((a, last))
            a = None
        i = j
    if a is not None:
        out.append((a, last))
    return out


def _substantive_paragraph(text: str, a: int, b: int) -> bool:
    lines = [ln for ln in text[a:b].splitlines() if ln.strip()]
    body = [ln for ln in lines if not is_non_substantive_line(ln)]
    words = sum(len(re.findall(r"[A-Za-z]{2,}", ln)) for ln in body)
    return words >= MIN_PARAGRAPH_WORDS and not DISPOSITION_LINE_RE.match(text[a:b].strip())


COUNSEL_LINE_RE = re.compile(r"argued the cause|filed (?:a )?briefs?\b|(?:were|was) on the briefs?|[Ww]ith (?:him|her|them) on "
                             r"the briefs?|for (?:the )?(?:petitioners?|respondents?|appellants?|appellees?) (?:urging|as amic)")


def _line_ends(text: str, lo: int, hi: int) -> list[int]:
    out, i = [], text.find("\n", lo)
    while i != -1 and i <= hi:
        out.append(i)
        i = text.find("\n", i + 1)
    return out


def _admissible_line_end(text: str, b: int) -> bool:
    """The line ending at ``b`` closes a complete sentence of substantive text, and the block it belongs to
    (back to the previous blank line, at most 1,500 characters) has no caption, notice or counsel lines."""
    a = text.rfind("\n", 0, b) + 1
    line = text[a:b]
    if not line.strip() or is_non_substantive_line(line) or COUNSEL_LINE_RE.search(line):
        return False
    if DISPOSITION_LINE_RE.match(line.strip()) or not ends_sentence(text, b):
        return False
    blank = text.rfind("\n\n", max(0, b - 1500), a)
    block = text[(blank + 2 if blank != -1 else max(0, b - 1500)):b]
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if any(NOTICE_RE.search(ln) or COUNSEL_LINE_RE.search(ln) for ln in lines):
        return False
    words = sum(len(re.findall(r"[A-Za-z]{2,}", ln)) for ln in lines if not is_non_substantive_line(ln))
    return words >= MIN_PARAGRAPH_WORDS


def _body_segment(seg: Segmentation):
    return seg.first("syllabus") or seg.first("majority") or seg.first("unknown")


ORDER_STRONG_RE = re.compile(r"(?m)^\s*(?:\d{1,3}\s*)?(?:It is so ordered|So ordered)\.?\s*$"
                             r"|^\s*(?:\d{1,3}\s*)?(?:Reversed|Affirmed|Vacated|Dismissed)(?: and remanded)?\.\s*$"
                             r"|^\s*(?:\d{1,3}\s*)?[^\n]{0,120}\bthe judgment\b[^\n]{0,160}\b(?:is|are)\s*$")
ORDER_JUDGMENT_RE = re.compile(
    r"\b(?:[Tt]he|[Tt]hat|[Tt]his|[Ii]ts|\w+['’]s?)(?:\s+contrary)?\s+(?:judgments?|decisions?)(?:\s+(?:of|below)\b[^.]{0,200}?)?\s+(?:is|are)\s+"
    r"(?:(?:therefore|hereby|accordingly|thus|consequently),?\s+)?(?:reversed|affirmed|vacated)\b"
    r"|\b[Ww]e\s+(?:therefore\s+|accordingly\s+|thus\s+|now\s+)?(?:reverse|affirm|vacate)(?:\s+the|\s+this|,|\.|\s+and)")


def _disposition_start(text: str, seg: Segmentation) -> int | None:
    """Start of the dispositive order of the majority opinion. LexGLUE texts often append footnotes after
    'It is so ordered.', so the order is the first order line or dispositive sentence after the opening fifth of
    the opinion (opening summaries such as '...and we reverse' come earlier), not the end of the segment."""
    m = seg.first("majority")
    if m is None:
        return None
    lo = m.start + (m.end - m.start) // 5            # an order is never in the opening fifth of the opinion
    cands = [x for x in (ORDER_STRONG_RE.search(text, lo, m.end), ORDER_JUDGMENT_RE.search(text, lo, m.end)) if x]
    if not cands:
        return None
    s = min(cands, key=lambda x: x.start())
    start = text.rfind("\n", 0, s.start()) + 1
    prev = ORDER_JUDGMENT_RE.search(text, max(lo, start - 600), start)  # "The judgment ... is reversed." just before
    return text.rfind("\n", 0, prev.start()) + 1 if prev else start


def insertion_point_v3(text: str, seg: Segmentation, min_offset: int = 200, position: str = "early") -> int | None:
    """A paragraph end that closes a complete sentence of substantive body text (see module notes).

    early: the first such paragraph end at least ``min_offset`` characters into the first body segment and
    before the dispositive order. late: the last such paragraph end of the majority opinion before its
    dispositive paragraph. Returns None when no admissible position exists (the item is then not generated).
    """
    stop = _disposition_start(text, seg)
    if position == "early":
        # first body segment with an admissible position: syllabus, then the opinion of the Court
        for body in (seg.first("syllabus"), seg.first("majority"), seg.first("unknown")):
            if body is None:
                continue
            ok = [b for b in _line_ends(text, body.start + min_offset, body.end)
                  if (stop is None or b < stop) and _admissible_line_end(text, b)]
            if ok:
                return ok[0]
        return None
    maj = seg.first("majority")
    if maj is None:
        return None
    ok = [b for b in _line_ends(text, maj.start + min_offset, maj.end)
          if (stop is None or b < stop) and _admissible_line_end(text, b)]
    if not ok:
        return None
    return ok[-1]


def insert_sentence_v3(text: str, pos: int, sentence: str) -> Edit:
    e = insert_sentence(text, pos, sentence)
    e.changed = [(a, b, "inserted_synthetic") for a, b, _ in e.changed]
    return e


def lexical_insertion_v3(text: str, seg: Segmentation, terms: list[str], template_idx: int,
                         position: str = "early") -> Edit | None:
    pos = insertion_point_v3(text, seg, position=position)
    if pos is None:
        return None
    e = insert_sentence_v3(text, pos, LEXICAL_TEMPLATES_V3[template_idx].format(terms=_join(terms)))
    e.meta.update({"terms": terms, "template": template_idx, "position_kind": position})
    return e


def citation_insertion_v3(text: str, seg: Segmentation, cites: list[str], template_idx: int) -> Edit | None:
    pos = insertion_point_v3(text, seg)
    if pos is None:
        return None
    e = insert_sentence_v3(text, pos, CITATION_TEMPLATES_V3[template_idx].format(cites=_join(cites)))
    e.meta.update({"cites": cites, "template": template_idx})
    return e


def majority_only_v3(text: str) -> Edit | None:
    """Header + opinion of the Court under v2 segmentation, with trailing separate-opinion headings, captions
    and reporter lines stripped from the end of the majority segment."""
    seg = segment_document_v2(text)
    h, m = seg.first("header"), seg.first("majority")
    if m is None or h is None:
        return None
    end = m.end
    lines = text[m.start:end].splitlines(keepends=True)
    while lines and (not lines[-1].strip() or is_non_substantive_line(lines[-1])):
        end -= len(lines.pop())
    new = text[h.start:h.end] + text[m.start:end]
    return Edit(new, [], {"kept": [[h.start, h.end], [m.start, end]]})
