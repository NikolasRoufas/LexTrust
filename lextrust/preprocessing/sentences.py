"""Sentence boundaries for U.S. Supreme Court opinions, with legal abbreviations and citations protected.

A period ends a sentence only if it is followed by whitespace and an upper-case letter, an opening quote or
parenthesis, a numbered item ("1.", "(a)") or the end of the text, and if the token before it is not a known
abbreviation, an initial or part of a citation ("U.S.C.", "v.", "S. Ct.", "F. 2d", "§ 1983.", "Id."). All
offsets refer to the original text; nothing is normalised.
"""

from __future__ import annotations

import re

ABBREVIATIONS = {
    "v", "vs", "u.s", "u.s.c", "u. s", "s", "ct", "s.ct", "l", "ed", "l.ed", "f", "supp", "f.supp", "stat", "pub",
    "no", "nos", "co", "corp", "inc", "ltd", "bros", "assn", "dept", "comm'n", "commr", "nat", "mfg", "r", "ry",
    "id", "ibid", "cf", "e.g", "i.e", "etc", "al", "et", "seq", "pp", "p", "n", "nn", "ch", "cl", "art", "amdt",
    "const", "j", "jj", "c.j", "mr", "mrs", "ms", "dr", "st", "ave", "app", "cir", "dist", "cert", "rev",
    "ann", "cong", "sess", "reg", "fed", "op", "ops", "jr", "sr", "gen", "gov", "atty", "sec", "secs", "ord",
    "tit", "par", "para", "subd", "subch", "pt", "vol", "eds", "rep", "res", "doc", "h.r", "s.rep",
    "u", "a", "b", "c", "d", "e", "g", "h", "k", "m", "o", "q", "t", "w", "x", "y", "z",
}
_END_CANDIDATE = re.compile(r"[.?!][\"'”’)\]]*(?=\s)")
_REPORTER = r"(?:F\.|U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.|F\.\s?Supp|So\.|P\.\s?\d|N\.\s?[EW]\.|S\.\s?[EW]\.|A\.\s?\d)"
_NEXT_OK = re.compile(r"\s+(?:[A-Z\"“'‘(\[*]|\d{1,2}\.\s|\([a-z0-9]{1,3}\)\s|\d{1,3}\s+(?:[A-Z*(\"“]|\d+\s+" + _REPORTER + r")"
                      r"|\d+\s+" + _REPORTER + r"|$)")
_TOKEN_BEFORE = re.compile(r"([A-Za-z'.]+)\.$")
_CITE_TAIL = re.compile(r"(?:\b\d+\s+(?:U\.\s?S\.|S\.\s?Ct\.|F\.\s?\d?d|L\.\s?Ed\.)\s*\d*|§+\s*[\d\w().-]+)\.$")


def _is_boundary(text: str, i: int) -> bool:
    """``i`` is the index just after a candidate sentence-final punctuation run."""
    if i >= len(text.rstrip()):
        return True
    j = i
    while j > 0 and text[j - 1] in "\"'”’)]":
        j -= 1
    k = i
    while k < len(text) and text[k].isspace():
        k += 1
    newline = "\n" in text[i:k]
    if text[j - 1] == ".":
        head = text[max(0, j - 40): j]
        if re.search(r"(?:^|\n|[.?!:]\s)\s*\d{1,2}\.$", head) or (j <= 3 and re.fullmatch(r"\s*\d{1,2}\.", head)):
            return False                 # enumerator of a numbered holding: "1. The Act ..."
        m = _TOKEN_BEFORE.search(head)
        if m:
            tok = m.group(1).lower().strip(".")
            if tok in ABBREVIATIONS or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", tok):
                return False
        if newline:
            return True
        if not _NEXT_OK.match(text, i):
            return False
        if _CITE_TAIL.search(head) and re.match(r"\s+\d+[^\S\n]+[a-z]", text[i:i + 12]):
            return False
        return True
    if text[j - 1] in "?!":
        return newline or bool(_NEXT_OK.match(text, i))
    return False                         # closing quote/parenthesis without terminal punctuation


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentence spans ``[a, b)`` within ``text[start:end]``, leading whitespace excluded."""
    end = len(text) if end is None else end
    out, a = [], start
    for m in _END_CANDIDATE.finditer(text, start, end):
        b = m.end()
        if _is_boundary(text, b):
            s = a
            while s < b and text[s].isspace():
                s += 1
            if s < b:
                out.append((s, b))
            a = b
    s = a
    while s < end and text[s].isspace():
        s += 1
    if s < end and text[s:end].strip():
        out.append((s, end))
    return out


def ends_sentence(text: str, i: int) -> bool:
    """True if a sentence ends exactly at ``i`` (ignoring whitespace before ``i``)."""
    j = i
    while j > 0 and text[j - 1].isspace():
        j -= 1
    if j == 0 or text[j - 1] not in ".?!\"'”’)]:":
        return False
    if text[j - 1] == ":":
        return False
    return _is_boundary(text, j) or j == len(text.rstrip())
