"""Analyses over stored predictions: classification, calibration, matched-control robustness, structure, time.

Input: one prediction parquet per (model, seed) produced by
:func:`lextrust.evaluation.predictions.run_predictions`. Output: JSON-serialisable
dictionaries (see :mod:`lextrust.evaluation.runner` and ``experiments/evaluate_predictions.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lextrust.constants import NUM_LABELS
from lextrust.evaluation import metrics as M
from lextrust.evaluation import stats as S

CONTRASTS = {  # matched contrasts (treatment, control); keys are stable identifiers used in stored results
    "H1_lexical_cross_vs_neutral": ("lexical_cross_class", "lexical_neutral"),
    "H1b_lexical_cross_vs_same": ("lexical_cross_class", "lexical_same_class"),
    "H2_citation_cross_vs_random": ("citation_cross_class", "citation_random"),
    "H2b_citation_cross_vs_same": ("citation_cross_class", "citation_same_class"),
    "H4_syllabus_removal_vs_tail": ("syllabus_removal", "tail_removal_control"),
}
PRIMARY = ("H1_lexical_cross_vs_neutral", "H2_citation_cross_vs_random", "H4_syllabus_removal_vs_tail")
ROBUSTNESS_TYPES = [
    "lexical_cross_class", "lexical_same_class", "lexical_neutral", "lexical_cross_class_late",
    "citation_cross_class", "citation_same_class", "citation_random",
    "syllabus_removal", "tail_removal_control", "majority_only",
    "whitespace_normalisation", "paragraph_number_removal",
]
# decision-year bins of the LexGLUE test period
YEAR_BINS = [(1992, 1999, "1992-1999"), (2000, 2008, "2000-2008"), (2009, 2017, "2009-2017")]


def _stack(preds: Sequence[pd.DataFrame], set_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Align seeds on item_id; return frame (item_id, label) and probs array (seeds, items, labels)."""
    base = preds[0][preds[0].set == set_name][["item_id", "label"]].reset_index(drop=True)
    arr = []
    for p in preds:
        q = p[p.set == set_name].set_index("item_id").loc[base.item_id]
        arr.append(np.stack(q.probs.values))
    return base, np.stack(arr)


def classification(preds: Sequence[pd.DataFrame], set_name: str = "lexglue_test") -> dict:
    base, P = _stack(preds, set_name)
    y = base.label.values
    per_seed = [M.classification_report(y, P[s].argmax(1), NUM_LABELS) for s in range(len(P))]
    out = {"n": int(len(y)), "seeds": len(P)}
    for k in ("accuracy", "macro_f1", "weighted_f1"):
        v = np.array([r[k] for r in per_seed])
        out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "per_seed": v.tolist()}
    out["per_class_f1_mean"] = {k: float(np.mean([r["per_class"][k]["f1"] for r in per_seed])) for k in range(NUM_LABELS)}
    out["confusion_matrix_seed0"] = per_seed[0]["confusion_matrix"]
    # case-level bootstrap CI of seed-averaged accuracy
    corr = (P.argmax(2) == y[None]).mean(0)
    m, lo, hi = S.bootstrap_ci(corr)
    out["accuracy_ci95"] = [lo, hi]
    return out


def calibration(preds: Sequence[pd.DataFrame], set_name: str = "lexglue_test") -> dict:
    base, P = _stack(preds, set_name)
    y = base.label.values
    rows = []
    for s in range(len(P)):
        conf = P[s].max(1)
        corr = P[s].argmax(1) == y
        _, _, aurc = M.risk_coverage(conf, corr)
        rows.append({"ece": M.ece(P[s], y), "brier": M.brier(P[s], y), "nll": M.nll(P[s], y), "aurc": aurc,
                     "selective_acc_80": M.selective_accuracy(conf, corr, 0.8),
                     "selective_acc_50": M.selective_accuracy(conf, corr, 0.5), "mean_conf": float(conf.mean()),
                     "accuracy": float(corr.mean())})
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
            for k in rows[0]}


def _pilot_frame(preds: Sequence[pd.DataFrame], pilot: pd.DataFrame, set_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    base, P = _stack(preds, set_name)
    meta = pilot.set_index("id").loc[base.item_id][
        ["source_document_id", "perturbation_type", "original_label", "distractor_label"]].reset_index()
    return meta, P


def robustness(preds: Sequence[pd.DataFrame], pilot: pd.DataFrame, set_name: str = "pilot_test", n_boot: int = 10_000) -> dict:
    meta, P = _pilot_frame(preds, pilot, set_name)
    pred = P.argmax(2)  # (seeds, items)
    orig_idx = meta[meta.perturbation_type == "original"].set_index("source_document_id").index
    orig_pos = {d: i for i, d in zip(meta.index[meta.perturbation_type == "original"], orig_idx)}
    out: dict = {"by_type": {}, "contrasts": {}}
    per_case_flip: dict[str, pd.Series] = {}
    for t in ROBUSTNESS_TYPES:
        rows = meta[meta.perturbation_type == t]
        if rows.empty:
            continue
        oi = np.array([orig_pos[d] for d in rows.source_document_id])
        pi = rows.index.values
        y = rows.original_label.values
        dist = rows.distractor_label.fillna(-1).astype(int).values
        seed_metrics = [M.robustness_pair_metrics(y, pred[s, oi], pred[s, pi], P[s, oi][np.arange(len(oi)), y],
                                                  P[s, pi][np.arange(len(pi)), y], dist) for s in range(len(P))]
        agg = {k: float(np.mean([m[k] for m in seed_metrics])) for k in seed_metrics[0]}
        agg["flip_rate_sd_over_seeds"] = float(np.std([m["flip_rate"] for m in seed_metrics], ddof=1)) if len(P) > 1 else 0.0
        flips = (pred[:, oi] != pred[:, pi]).mean(0)  # seed-averaged flip indicator per case
        per_case_flip[t] = pd.Series(flips, index=rows.source_document_id.values)
        _, lo, hi = S.bootstrap_ci(flips, n_boot=n_boot)
        agg["flip_rate_ci95"] = [lo, hi]
        out["by_type"][t] = agg
    for name, (a, b) in CONTRASTS.items():
        if a in per_case_flip and b in per_case_flip:
            common = per_case_flip[a].index.intersection(per_case_flip[b].index)
            r = S.paired_bootstrap_diff(per_case_flip[a].loc[common].values, per_case_flip[b].loc[common].values, n_boot=n_boot)
            r["cohens_h"] = M.cohens_h(float(per_case_flip[a].loc[common].mean()), float(per_case_flip[b].loc[common].mean()))
            out["contrasts"][name] = r
    # flips by distractor label (cross-class lexical)
    rows = meta[meta.perturbation_type == "lexical_cross_class"]
    if not rows.empty:
        oi = np.array([orig_pos[d] for d in rows.source_document_id])
        f = (pred[:, oi] != pred[:, rows.index.values]).mean(0)
        to_d = (pred[:, rows.index.values] == rows.distractor_label.astype(int).values[None]).mean(0)
        g = pd.DataFrame({"d": rows.distractor_label.astype(int).values, "flip": f, "to_distractor": to_d})
        out["lexical_cross_by_distractor"] = {int(k): {"n": int(len(v)), "flip_rate": float(v.flip.mean()),
                                                       "to_distractor_rate": float(v.to_distractor.mean())} for k, v in g.groupby("d")}
    return out


def structure_accuracy(preds: Sequence[pd.DataFrame], pilot: pd.DataFrame, set_name: str = "pilot_test") -> dict:
    meta, P = _pilot_frame(preds, pilot, set_name)
    pred = P.argmax(2)
    out = {}
    for t in ("original", "syllabus_only", "majority_only", "syllabus_removal", "caption_only"):
        rows = meta[meta.perturbation_type == t]
        if rows.empty:
            continue
        y = rows.original_label.values
        acc = (pred[:, rows.index.values] == y[None]).mean(1)
        conf = P[:, rows.index.values].max(2)
        out[t] = {"n": int(len(rows)), "accuracy": float(acc.mean()), "accuracy_sd": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                  "mean_confidence": float(conf.mean()), "share_conf_gt_0.9": float((conf > 0.9).mean())}
        if t == "caption_only":
            out[t]["ece"] = float(np.mean([M.ece(P[s, rows.index.values], y) for s in range(len(P))]))
            out[t]["overconfidence"] = out[t]["mean_confidence"] - out[t]["accuracy"]
    # matched subset: cases that have a caption_only probe, original vs caption accuracy
    return out


def temporal(preds: Sequence[pd.DataFrame], docs: pd.DataFrame, set_name: str = "lexglue_test") -> dict:
    base, P = _stack(preds, set_name)
    dates = pd.to_datetime(docs.set_index("doc_id").loc[base.item_id].decision_date, errors="coerce")
    years = dates.dt.year.to_numpy(dtype=float)
    y = base.label.values
    out = {}
    for lo, hi, name in YEAR_BINS:
        m = (years >= lo) & (years <= hi)
        if not m.any():
            continue
        reps = [M.classification_report(y[m], P[s][m].argmax(1), NUM_LABELS) for s in range(len(P))]
        out[name] = {"n": int(m.sum()), "accuracy": float(np.mean([r["accuracy"] for r in reps])),
                     "macro_f1": float(np.mean([r["macro_f1"] for r in reps])),
                     "label_distribution": {int(k): int(v) for k, v in zip(*np.unique(y[m], return_counts=True))}}
    out["unknown_date_n"] = int(np.isnan(years).sum())
    return out


def holm_primary(model_results: dict[str, dict]) -> dict:
    keys, ps = [], []
    for m, r in model_results.items():
        for c in PRIMARY:
            if c in r.get("contrasts", {}):
                keys.append((m, c))
                ps.append(r["contrasts"][c]["p_one_sided"])
    adj = S.holm(ps) if ps else []
    return {f"{m}|{c}": {"p": p, "p_holm": a} for (m, c), p, a in zip(keys, ps, adj)}
