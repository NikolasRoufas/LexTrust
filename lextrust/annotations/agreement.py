"""Inter-annotator agreement and adjudicated label preservation for the human validation round (scorer 2.0).

usage:
  python -m lextrust.annotations.agreement A1.xlsx A2.xlsx --key key.csv [--adjudicated adjudication.xlsx]

Acceptance thresholds (unchanged from the pre-specified protocol): Cohen's kappa >= 0.6 on label preservation,
>= 200 adjudicated edited items, preservation rate >= 0.9 among them. Scorer 2.0 changes how those quantities are
computed, not the thresholds (see docs/evaluation.md, "Scorer amendments"):

1. Inputs are validated: duplicate or unknown item keys, values outside the allowed set and blanks are counted and
   reported; any invalid input makes the result INCOMPLETE rather than silently dropping rows.
2. Unmodified control items are scored separately (attention checks) and never enter kappa or the 200-item count.
3. Kappa is computed on edited items rated by both annotators, over {yes, no, unsure}; it is reported as undefined
   (None, with the reason) when expected agreement is 1 (e.g. both annotators always answer "yes").
4. An item is adjudicated when both annotators give the same decided value (yes/no) or when the adjudicator
   resolves it to yes/no. Disagreements and "unsure" ratings without an adjudication are unresolved; adjudicator
   "unclear" is counted separately. Adjudication entries for items the annotators agreed on are reported, not
   applied. Unresolved items make the result INCOMPLETE.
5. Denominators are explicit; a Wilson interval and a case-level (cluster) bootstrap interval accompany the
   preservation rate, because several items come from the same opinion.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter

import pandas as pd

SCORER_VERSION = "2.0.0"
CONTROL_TYPES = {"original"}
VALID_A = {"yes", "no", "unsure"}
VALID_ADJ = {"yes", "no", "unclear"}
VALID_B = {"yes", "partial", "no"}
THRESHOLDS = {"kappa_min": 0.6, "n_adjudicated_min": 200, "preservation_min": 0.9}


def cohens_kappa(a: list[str], b: list[str]) -> tuple[float | None, str | None]:
    """Cohen's kappa; (None, reason) when it is undefined."""
    if len(a) != len(b):
        raise ValueError("rating lists differ in length")
    if not a:
        return None, "no items rated by both annotators"
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    if pe >= 1.0:
        return None, "undefined: expected agreement is 1 (both annotators used a single category)"
    return (po - pe) / (1 - pe), None


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def cluster_bootstrap(values: dict[str, str], cluster: dict[str, str], b: int = 2000, seed: int = 0) -> list[float] | None:
    """95% percentile interval of the yes-rate, resampling source opinions (clusters) with replacement."""
    by: dict[str, list[int]] = {}
    for k, v in values.items():
        by.setdefault(cluster.get(k, k), []).append(int(v == "yes"))
    groups = list(by.values())
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(b):
        s = [groups[rng.randrange(len(groups))] for _ in groups]
        n = sum(len(g) for g in s)
        stats.append(sum(sum(g) for g in s) / n)
    stats.sort()
    return [round(stats[int(0.025 * b)], 4), round(stats[int(0.975 * b) - 1], 4)]


def _clean(df: pd.DataFrame, col: str, valid: set[str], known: set[str] | None) -> tuple[dict[str, str], dict]:
    """Map item_key -> normalised value, with counts of every kind of problem."""
    keys = df["item_key"].astype(str).str.strip()
    vals = df[col].astype(str).str.strip().str.lower() if col in df else pd.Series([""] * len(df))
    dup = sorted(set(keys[keys.duplicated(keep=False)]))
    out, blank, invalid, unknown = {}, [], [], []
    for k, v in zip(keys, vals):
        if k in dup:
            continue
        if known is not None and k not in known:
            unknown.append(k)
            continue
        if v in ("", "nan", "none"):
            blank.append(k)
        elif v not in valid:
            invalid.append(k)
        else:
            out[k] = v
    return out, {"rows": int(len(df)), "duplicate_keys": dup, "unknown_keys": sorted(unknown),
                 "blank": len(blank), "invalid_values": sorted(invalid)}


def agreement_report(a1: pd.DataFrame, a2: pd.DataFrame, adjudicated: pd.DataFrame | None, key: pd.DataFrame,
                     n_boot: int = 2000) -> dict:
    """Task A report. ``key`` needs item_key and perturbation_type (and source_document_id for case clustering)."""
    kt = dict(zip(key.item_key.astype(str), key.perturbation_type.astype(str)))
    cluster = dict(zip(key.item_key.astype(str), key.get("source_document_id", key.item_key).astype(str)))
    known = set(kt)
    r1, q1 = _clean(a1, "A_preserved", VALID_A, known)
    r2, q2 = _clean(a2, "A_preserved", VALID_A, known)
    edits = {k for k, t in kt.items() if t not in CONTROL_TYPES}
    controls = known - edits
    out: dict = {"scorer_version": SCORER_VERSION, "thresholds": THRESHOLDS,
                 "items_in_key": {"edited": len(edits), "controls": len(controls)},
                 "input_checks": {"annotator_1": q1, "annotator_2": q2}}
    # agreement on edited items rated (validly) by both
    both = sorted(k for k in edits if k in r1 and k in r2)
    x, y = [r1[k] for k in both], [r2[k] for k in both]
    kappa, why = cohens_kappa(x, y)
    out["agreement"] = {
        "n_edited_rated_by_both": len(both),
        "n_edited_missing_or_invalid": {"annotator_1": len(edits - set(r1)), "annotator_2": len(edits - set(r2))},
        "raw_agreement": round(sum(i == j for i, j in zip(x, y)) / len(both), 4) if both else None,
        "kappa": None if kappa is None else round(kappa, 4), "kappa_undefined_reason": why,
        "marginals": {"annotator_1": dict(Counter(x)), "annotator_2": dict(Counter(y))},
        "unsure_ratings": {"annotator_1": x.count("unsure"), "annotator_2": y.count("unsure")},
    }
    # adjudication
    adj, qa = ({}, None)
    if adjudicated is not None:
        adj, qa = _clean(adjudicated, "adj_preserved", VALID_ADJ, known)
        out["input_checks"]["adjudication"] = qa
    final, unresolved, unclear, ignored = {}, [], [], []
    route = Counter()
    for k in sorted(edits):
        v1, v2 = r1.get(k), r2.get(k)
        if v1 is not None and v1 == v2 and v1 in ("yes", "no"):
            final[k] = v1
            route["annotators_agreed"] += 1
            if k in adj:
                ignored.append(k)
        elif k in adj and adj[k] in ("yes", "no"):
            final[k] = adj[k]
            route["adjudicator"] += 1
        elif k in adj:
            unclear.append(k)
        else:
            unresolved.append(k)
    decided = final
    n_yes = sum(v == "yes" for v in decided.values())
    out["adjudication"] = {
        "n_adjudicated_edited": len(decided),
        "by_route": {"annotators_agreed": route["annotators_agreed"], "adjudicator": route["adjudicator"]},
        "n_unclear_after_adjudication": len(unclear), "n_unresolved": len(unresolved),
        "unresolved_keys": unresolved[:50], "adjudication_entries_ignored_on_agreed_items": ignored,
    }
    out["preservation"] = {
        "denominator": "edited items with a final yes/no decision",
        "n": len(decided), "n_yes": n_yes,
        "rate": round(n_yes / len(decided), 4) if decided else None,
        "wilson_95": wilson(n_yes, len(decided)),
        "case_bootstrap_95": cluster_bootstrap(decided, cluster, n_boot) if decided else None,
        "n_source_opinions": len({cluster[k] for k in decided}),
        "conservative_rate_all_edited": round(n_yes / len(edits), 4) if edits else None,
        "by_type": {t: {"n": sum(kt[k] == t for k in decided),
                        "n_yes": sum(v == "yes" for k, v in decided.items() if kt[k] == t)}
                    for t in sorted({kt[k] for k in decided})},
    }
    out["controls"] = {
        "n": len(controls),
        "annotator_1": dict(Counter(r1[k] for k in controls if k in r1)),
        "annotator_2": dict(Counter(r2[k] for k in controls if k in r2)),
        "note": "unmodified items; attention checks only, excluded from kappa and the adjudicated count",
    }
    reasons = []
    bad_input = any(q and (q["duplicate_keys"] or q["unknown_keys"] or q["invalid_values"]) for q in (q1, q2, qa))
    if bad_input:
        reasons.append("invalid input: duplicate keys, unknown keys or invalid values")
    if unresolved:
        reasons.append(f"{len(unresolved)} edited items unresolved")
    if kappa is None:
        reasons.append(f"kappa {why}")
    incomplete = bool(reasons)
    fail = []
    if kappa is not None and kappa < THRESHOLDS["kappa_min"]:
        fail.append(f"kappa {kappa:.3f} < {THRESHOLDS['kappa_min']}")
    if len(decided) < THRESHOLDS["n_adjudicated_min"]:
        fail.append(f"{len(decided)} adjudicated edited items < {THRESHOLDS['n_adjudicated_min']}")
    if decided and n_yes / len(decided) < THRESHOLDS["preservation_min"]:
        fail.append(f"preservation {n_yes / len(decided):.3f} < {THRESHOLDS['preservation_min']}")
    out["meets_validation_thresholds"] = "INCOMPLETE" if incomplete else ("NO" if fail else "YES")
    out["reasons"] = reasons + fail
    return out


def evidence_report(b1: pd.DataFrame, b2: pd.DataFrame, key: pd.DataFrame | None = None) -> dict:
    """Task B: agreement on B_decisive (yes/partial/no); descriptive only (no acceptance threshold)."""
    known = set(key.item_key.astype(str)) if key is not None else None
    r1, q1 = _clean(b1, "B_decisive", VALID_B, known)
    r2, q2 = _clean(b2, "B_decisive", VALID_B, known)
    both = sorted(set(r1) & set(r2))
    x, y = [r1[k] for k in both], [r2[k] for k in both]
    kappa, why = cohens_kappa(x, y)
    agreed = [i for i, j in zip(x, y) if i == j]
    return {"scorer_version": SCORER_VERSION, "input_checks": {"annotator_1": q1, "annotator_2": q2},
            "n_rated_by_both": len(both), "kappa": None if kappa is None else round(kappa, 4),
            "kappa_undefined_reason": why, "agreed_counts": dict(Counter(agreed)),
            "marginals": {"annotator_1": dict(Counter(x)), "annotator_2": dict(Counter(y))}}


def read_table(path: str, sheet: str) -> pd.DataFrame:
    """CSV, or the named sheet of an annotation workbook (.xlsx)."""
    if path.endswith(".xlsx"):
        return pd.read_excel(path, sheet_name=sheet, dtype=str).fillna("")
    return pd.read_csv(path, dtype=str).fillna("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a1")
    ap.add_argument("a2")
    ap.add_argument("--key", required=True)
    ap.add_argument("--adjudicated")
    ap.add_argument("--task-b", action="store_true", help="also score Task B (sheet 'Task B')")
    a = ap.parse_args()
    key = pd.read_csv(a.key, dtype=str)
    res = {"task_a": agreement_report(read_table(a.a1, "Task A"), read_table(a.a2, "Task A"),
                                      read_table(a.adjudicated, "Adjudication") if a.adjudicated else None, key)}
    if a.task_b:
        res["task_b"] = evidence_report(read_table(a.a1, "Task B"), read_table(a.a2, "Task B"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
