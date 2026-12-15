"""Rule-based *silver* evidence spans (never presented as human or gold annotation).

Two structural cues identify text that states the legal issue of a SCOTUS case:

* the ``Held:`` paragraph of the Reporter's syllabus (summary of the holding);
* question-presented sentences in the majority opinion ("The question presented
  is whether ...", "We granted certiorari to decide ...").

These are candidates for a planned gold evidence annotation round (two annotators +
adjudication). They are used here only as a
*silver* reference for attribution-overlap diagnostics, which are reported
separately from faithfulness metrics.
"""

from __future__ import annotations

import re

from lextrust.preprocessing.segment import Segmentation

QP_RE = re.compile(
    r"(?:[^.\n]{0,200})(?:"
    r"[Tt]he question(?:s)? presented (?:is|are|in this case is)"
    r"|[Ww]e granted certiorari(?: [^.]{0,60})? to (?:decide|resolve|consider|determine|address)"
    r"|[Tt]his case (?:presents|requires us to decide|raises) the (?:question|issue)"
    r"|[Tt]he (?:question|issue) (?:before us|in this case|we must decide|for decision) is"
    r"|[Ww]e (?:must decide|are asked to decide|consider|address) whether"
    r")[^.]{0,600}\."
)
HELD_RE = re.compile(r"Held:\s")


def held_paragraph(text: str, seg: Segmentation) -> tuple[int, int] | None:
    s = seg.first("syllabus")
    if s is None:
        return None
    m = HELD_RE.search(text, s.start, s.end)
    if not m:
        return None
    end = text.find("\n", m.end())
    end = s.end if end == -1 or end > s.end else end
    # some extractions keep the first numbered sub-holding on following lines; cap at 1,500 chars
    return m.start(), min(end, m.start() + 1500)


def question_presented(text: str, seg: Segmentation, max_spans: int = 2) -> list[tuple[int, int]]:
    m_seg = seg.first("majority")
    if m_seg is None:
        return []
    out = []
    window_end = min(m_seg.end, m_seg.start + 8000)
    for m in QP_RE.finditer(text, m_seg.start, window_end):
        st = m.start()
        # start at the beginning of the sentence
        prev = max(text.rfind(". ", m_seg.start, st), text.rfind("\n", m_seg.start, st))
        st = prev + 1 if prev >= m_seg.start else st
        while st < m.end() and text[st].isspace():
            st += 1
        out.append((st, m.end()))
        if len(out) >= max_spans:
            break
    return out


def silver_spans(text: str, seg: Segmentation) -> list[tuple[int, int, str]]:
    spans = []
    h = held_paragraph(text, seg)
    if h:
        spans.append((h[0], h[1], "rule:syllabus_held_paragraph"))
    for a, b in question_presented(text, seg):
        spans.append((a, b, "rule:question_presented_sentence"))
    return spans


# ---------------------------------------------------------------------------------------------------------
# Extractor v2 (release 0.1.0). The v1 functions above are unchanged so that the frozen pilot rebuilds
# byte-identically. v2 corrects the failure modes found when the v0.2 annotation sample was screened:
# empty "Held:" headings, disposition-only passages, numbered holdings on the following line, fixed
# 1,500-character cuts, sentence boundaries broken by legal abbreviations or spliced page references, and vague
# certiorari sentences. Every span is a run of complete sentences of the authentic text, and its provenance names
# the document part it comes from (syllabus = Reporter's headnote, not part of the opinion; opinion = majority).
# ---------------------------------------------------------------------------------------------------------
from lextrust.preprocessing.sentences import sentence_spans  # noqa: E402

EXTRACTOR_VERSION_V2 = "2.0.0"
PROV_SYLLABUS_HOLDING = "rule:v2:syllabus_holding"
PROV_OPINION_QUESTION = "rule:v2:opinion_question_presented"
PROV_OPINION_HOLDING = "rule:v2:opinion_holding_statement"

PAGE_REF_RE = re.compile(r"^\(?P{1,2}p?\.\s*[\d_\-–, ]+\.?\)?$|^Pp\.\s*_+")
DISPOSITION_RE = re.compile(
    r"^(?:\d{1,2}\.\s*|\([a-z]\)\s*)?(?:"
    r"(?:the\s+)?(?:judgments?|decisions?|orders?|writ of certiorari)\b[^.]{0,160}?\b(?:is|are|was|be)\s+"
    r"(?:reversed|affirmed|vacated|remanded|dismissed|modified|set aside)"
    r"|(?:reversed|affirmed|vacated|remanded|dismissed|so ordered|it is so ordered)\b"
    r")[^.]{0,120}[.]?$", re.I)
SPLICE_RE = re.compile(r"\d\.(?=[A-Z][A-Z0-9]{1,}\S*)")
NON_SUBSTANTIVE_RE = re.compile(
    r"^(?:\d{1,3}\s+)?\d+\s+(?:F\.|U\.\s?S\.|S\.\s?Ct\.|F\.\s?Supp|So\.|P\.|N\.\s?[EW]\.|S\.\s?[EW]\.|A\.)"
    r"|delivered the (?:opinion of the Court|Court's opinion)|announced the judgment of the Court"
    r"|filed (?:an? )?(?:concurring|dissenting|opinion)|joined\.?$|took no part")
QP_CUE_RE = re.compile(
    r"[Tt]he question(?:s)? presented (?:is|are|in this case is|here is)"
    r"|[Ww]e granted certiorari\b[^.]{0,80}?\bto (?:decide|resolve|consider|determine|address)"
    r"|[Tt]his case (?:presents|requires us to decide|raises) (?:the|a) (?:question|issue)"
    r"|[Tt]he (?:question|issue) (?:here|before us|in this case|we must decide|for decision|presented here) is"
    r"|[Ww]e (?:must decide|are asked to decide|consider|address|decide) whether")
VAGUE_RE = re.compile(r"\b(?:split|conflict|disagreement)s?\b", re.I)
HOLDING_CUE_RE = re.compile(r"^(?:[A-Z][^.]{0,40},\s*)?[Ww]e (?:therefore |now |accordingly )?(?:hold|conclude) that\b")
MAX_SPAN_CHARS = 900


def _clean_end(text: str, a: int, b: int) -> int:
    """Cut a sentence before a spliced page reference such as 'Pp. 1389-1396.SC2S(a)'."""
    m = SPLICE_RE.search(text, a, b)
    return m.start() + 2 if m else b


def _substantive(text: str, a: int, b: int) -> bool:
    s = text[a:b].strip()
    body = re.sub(r"^Held:\s*", "", s).strip()
    if not body or PAGE_REF_RE.match(body):
        return False
    if DISPOSITION_RE.match(body) or NON_SUBSTANTIVE_RE.search(body):
        return False
    return len(re.findall(r"[A-Za-z]{3,}", body)) >= 4


def held_passage_v2(text: str, seg: Segmentation) -> tuple[int, int] | None:
    """Complete sentences of the syllabus holding: skips an empty 'Held:' heading, bare dispositions and page
    references; follows a numbered holding onto the next lines; adds sentences up to MAX_SPAN_CHARS without
    cutting inside a sentence."""
    s = seg.first("syllabus")
    if s is None:
        return None
    m = HELD_RE.search(text, s.start, s.end)
    if not m:
        return None
    sents = [(a, _clean_end(text, a, b)) for a, b in sentence_spans(text, m.start(), s.end)]
    start = end = None
    for a, b in sents:
        if start is None:
            if _substantive(text, a, b):
                start, end = a, b
                if text[a:b].lstrip().startswith("Held:"):          # drop the heading itself from the span
                    start = a + text[a:b].index("Held:") + len("Held:")
                    while start < b and text[start].isspace():
                        start += 1
            continue
        piece = text[a:b].strip()
        if PAGE_REF_RE.match(piece) or DISPOSITION_RE.match(piece) or NON_SUBSTANTIVE_RE.search(piece) \
                or re.match(r"^(?:\d{1,3}\s+)?(?:\d{1,2}\.|\([a-z]\))\s", piece):
            break                                                       # next sub-holding or page reference
        if b - start > MAX_SPAN_CHARS:
            break
        end = b
    return (start, end) if start is not None else None


def _opinion_window(seg: Segmentation, chars: int = 8000) -> tuple[int, int] | None:
    m = seg.first("majority")
    return None if m is None else (m.start, min(m.end, m.start + chars))


def question_presented_v2(text: str, seg: Segmentation) -> tuple[int, int] | None:
    """First complete question-presented sentence of the majority opinion that states the question itself.
    Sentences that contain 'whether' are preferred; a sentence ending in ':' is extended by the following
    sentence; certiorari sentences that only mention a split or conflict of authority are skipped."""
    w = _opinion_window(seg)
    if w is None:
        return None
    sents = sentence_spans(text, *w)
    for need_whether in (True, False):
        for i, (a, b) in enumerate(sents):
            sent = text[a:b]
            if not QP_CUE_RE.search(sent) or NON_SUBSTANTIVE_RE.search(sent):
                continue
            if need_whether and "whether" not in sent:
                continue
            if VAGUE_RE.search(sent) and "whether" not in sent:
                continue
            if len(re.findall(r"[A-Za-z]{3,}", sent)) < 10:
                continue
            if sent.rstrip().endswith(":") and i + 1 < len(sents):
                b = sents[i + 1][1]
            if b - a > 2 * MAX_SPAN_CHARS:
                continue
            return a, b
    return None


def holding_statement_v2(text: str, seg: Segmentation) -> tuple[int, int] | None:
    """First 'We hold that ...' / 'We conclude that ...' sentence in the opening of the majority opinion."""
    w = _opinion_window(seg)
    if w is None:
        return None
    for a, b in sentence_spans(text, *w):
        if HOLDING_CUE_RE.search(text[a:b]) and len(re.findall(r"[A-Za-z]{3,}", text[a:b])) >= 8 \
                and b - a <= 2 * MAX_SPAN_CHARS:
            return a, b
    return None


def silver_spans_v2(text: str, seg: Segmentation) -> list[tuple[int, int, str]]:
    """Silver evidence spans (start, end, provenance); every span is verified to be a non-empty, whitespace-
    trimmed substring of ``text``."""
    out = []
    for fn, prov in ((held_passage_v2, PROV_SYLLABUS_HOLDING), (question_presented_v2, PROV_OPINION_QUESTION),
                     (holding_statement_v2, PROV_OPINION_HOLDING)):
        r = fn(text, seg)
        if r is None:
            continue
        a, b = r
        while True:                                   # leading paragraph numbers / section stars are not evidence
            m = re.match(r"(?:\d{1,3}|\*)\s+(?=\S)", text[a:b])
            if not m:
                break
            a += m.end()
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a and text[a:b].strip() == text[a:b] and not any(a < y and x < b for x, y, _ in out):
            out.append((a, b, prov))
    return out
