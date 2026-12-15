"""Data-integrity audits: duplicates, near-duplicates, case grouping, leakage.

All functions are pure and return JSON-serialisable dictionaries so that audits
can be written to ``reports/*.json`` and re-checked in tests.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

_WS = re.compile(r"\s+")


def normalise_for_dedup(text: str) -> str:
    """Lower-case, NFKC-normalise and collapse whitespace."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()


def exact_duplicate_groups(texts: Sequence[str], normalise: bool = True) -> list[list[int]]:
    """Indices of documents whose (normalised) text is identical; groups of size >= 2."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(texts):
        key = normalise_for_dedup(t) if normalise else t
        buckets[hashlib.sha256(key.encode("utf-8")).hexdigest()].append(i)
    return [g for g in buckets.values() if len(g) > 1]


def shingles(text: str, k: int = 5) -> set[str]:
    toks = normalise_for_dedup(text).split()
    return {" ".join(toks[i : i + k]) for i in range(max(1, len(toks) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(
    texts: Sequence[str], threshold: float = 0.8, num_perm: int = 128, k: int = 5, seed: int = 13
) -> list[tuple[int, int, float]]:
    """MinHash-LSH candidate pairs, confirmed with exact shingle Jaccard >= ``threshold``."""
    from datasketch import MinHash, MinHashLSH

    sh = [shingles(t, k) for t in texts]
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    mh = []
    for i, s in enumerate(sh):
        m = MinHash(num_perm=num_perm, seed=seed)
        for x in s:
            m.update(x.encode("utf-8"))
        lsh.insert(str(i), m)
        mh.append(m)
    pairs = set()
    for i, m in enumerate(mh):
        for j in lsh.query(m):
            j = int(j)
            if j > i:
                pairs.add((i, j))
    out = []
    for i, j in sorted(pairs):
        J = jaccard(sh[i], sh[j])
        if J >= threshold:
            out.append((i, j, round(J, 4)))
    return out


def cross_split_violations(groups: Iterable[Iterable[int]], splits: Sequence[str]) -> list[dict]:
    """Groups (duplicates or same case) whose members fall in more than one split."""
    bad = []
    for g in groups:
        g = list(g)
        ss = sorted({splits[i] for i in g})
        if len(ss) > 1:
            bad.append({"members": g, "splits": ss})
    return bad


def case_groups(case_ids: Sequence[str | None]) -> list[list[int]]:
    """Indices sharing the same non-null case identifier (size >= 2)."""
    b: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(case_ids):
        if isinstance(c, str) and c:
            b[c].append(i)
    return [g for g in b.values() if len(g) > 1]


def temporal_order_violations(dates: Sequence[str | None], splits: Sequence[str], order=("train", "validation", "test")) -> dict:
    """Check that every dated document of split k is no later than every dated document of split k+1."""
    rng = {}
    for s in order:
        ds = sorted(d for d, sp in zip(dates, splits) if sp == s and isinstance(d, str) and d)
        rng[s] = (ds[0], ds[-1]) if ds else (None, None)
    viol = []
    pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1 :]]
    for a, b in pairs:
        if rng[a][1] and rng[b][0] and rng[a][1] > rng[b][0]:
            viol.append({"earlier": a, "later": b, "max_earlier": rng[a][1], "min_later": rng[b][0]})
    return {"ranges": rng, "violations": viol}


def label_distribution(labels: Sequence[int], splits: Sequence[str]) -> dict[str, dict[int, int]]:
    out: dict[str, Counter] = defaultdict(Counter)
    for y, s in zip(labels, splits):
        out[s][int(y)] += 1
    return {s: dict(sorted(c.items())) for s, c in out.items()}


def encoding_issues(texts: Sequence[str]) -> dict:
    """Count documents with replacement characters, control characters or mojibake markers."""
    repl = ctrl = moj = 0
    for t in texts:
        if "�" in t:
            repl += 1
        if any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in t):
            ctrl += 1
        if re.search(r"Ã.|â€", t):
            moj += 1
    return {"replacement_char_docs": repl, "control_char_docs": ctrl, "mojibake_marker_docs": moj}


BOILERPLATE_MARKERS = ("Visiting the Court", "Touring the Building", "Enter Search Text")
NON_MERITS_RE = re.compile(r"(?m)^\s*Statement of [A-Z]+|respecting (?:the )?denial of (?:the petition|certiorari)", re.I)


def quality_flags(text: str) -> list[str]:
    """Document-level quality flags (label-blind)."""
    flags = []
    head = text[:3000]
    if any(m in head for m in BOILERPLATE_MARKERS):
        flags.append("web_boilerplate")
    if NON_MERITS_RE.search(head):
        flags.append("statement_or_cert_denial")
    if len(text) < 2000:
        flags.append("very_short")
    return flags
