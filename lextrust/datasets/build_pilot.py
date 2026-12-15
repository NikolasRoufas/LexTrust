"""Build the Phase A pilot challenge sets (dev from LexGLUE validation, test from LexGLUE test).

Order of operations (leakage control):
1. Source documents keep their LexGLUE split (chronological; no case appears in two splits).
2. Pilot cases are sampled per split BEFORE any perturbation is generated.
3. Lexicon and citation pools are estimated from the TRAIN split only.
4. Every derived example inherits the split of its source document.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from lextrust.annotations.silver import silver_spans
from lextrust.constants import COURT, JURISDICTION, LEXGLUE_LICENSE, NUM_LABELS
from lextrust.datasets.schema import ChallengeExample, ProvenanceEntry, Span
from lextrust.perturbations import generators as G
from lextrust.perturbations.lexicon import build_lexicon
from lextrust.preprocessing.segment import Segment, Segmentation


def _seg_from_dict(d: dict) -> Segmentation:
    return Segmentation(d["status"], [Segment(**s) for s in d["segments"]])


def sample_cases(df: pd.DataFrame, split: str, n: int, min_per_class: int, rng: random.Random, cfg: dict) -> list[str]:
    s = cfg["sampling"]
    pool = df[
        (df.lexglue_split == split)
        & df.alignment_confidence.isin(s["require_alignment"])
        & (df.segmentation_status == s["require_segmentation"])
        & ~df.quality_flags.fillna("").str.contains("|".join(s["exclude_quality_flags"]))
    ]
    by = {k: sorted(g.doc_id) for k, g in pool.groupby("label")}
    chosen: list[str] = []
    for k in sorted(by):
        take = min(len(by[k]), min_per_class)
        chosen += rng.sample(by[k], take)
    rest = sorted(set(pool.doc_id) - set(chosen))
    # fill proportionally to the split's label distribution
    remaining = n - len(chosen)
    if remaining > 0:
        w = pool.set_index("doc_id").loc[rest].label
        props = w.value_counts(normalize=True)
        for k, p in props.items():
            cand = sorted(set(w[w == k].index))
            take = min(len(cand), int(round(p * remaining)))
            chosen += rng.sample(cand, take)
    return sorted(chosen)[:n] if len(chosen) > n else sorted(chosen)


def citation_pool(scdb: pd.DataFrame, max_date: str) -> dict[int, list[str]]:
    """Authentic SCDB citations of cases decided no later than ``max_date`` (last train decision)."""
    dates = pd.to_datetime(scdb.dateDecision, format="%m/%d/%Y")
    sc = scdb[(dates <= pd.Timestamp(max_date)) & (scdb.usCite != "") & (scdb.issueArea != "")]
    sc = sc.drop_duplicates("caseId")
    out: dict[int, list[str]] = {}
    for r in sc.itertuples():
        year = int(r.dateDecision.split("/")[-1])
        out.setdefault(int(r.issueArea) - 1, []).append(G.format_citation(r.caseName, r.usCite, year))
    return {k: sorted(v) for k, v in out.items()}


class Builder:
    def __init__(self, root: Path, cfg: dict):
        self.root, self.cfg = root, cfg
        self.df = pd.read_parquet(root / cfg["source"]["documents"]).set_index("doc_id", drop=False)
        self.segs = json.load(open(root / cfg["source"]["segments"]))
        scdb = pd.read_csv(root / cfg["source"]["scdb_csv"], encoding="latin-1", dtype=str, keep_default_na=False)
        tr = self.df[self.df.lexglue_split == "train"]
        self.lex = build_lexicon(tr.text.tolist(), tr.label.tolist(), cfg["lexicon"]["top_k"], cfg["lexicon"]["neutral_k"])
        self.cites = citation_pool(scdb, tr.decision_date.dropna().max())
        self.counter = Counter()

    def _id(self, family: str) -> str:
        self.counter[family] += 1
        return f"lextrust-scotus-{family}-{self.counter[family]:06d}"

    def _ex(self, doc, family, ptype, text, *, task, is_control, label_preserving, expected, distractor=None,
            changed=(), evidence=(), opinion_type="full_document", pair_id, method, status="candidate", notes=()):
        return ChallengeExample(
            id=self._id(family), source_document_id=doc.doc_id, scdb_case_id=doc.scdb_case_id,
            source_url=doc.source_url, jurisdiction=JURISDICTION, court=COURT, decision_date=doc.decision_date,
            opinion_type=opinion_type, task=task, original_text_sha256=doc.text_sha256, modified_text=text,
            original_label=int(doc.label), expected_label=expected, distractor_label=distractor,
            perturbation_type=ptype, perturbation_family=family, is_control=is_control,
            label_preserving=label_preserving, changed_spans=list(changed), evidence_spans=list(evidence),
            pair_id=pair_id, generation_method=method, generator_version=G.GENERATOR_VERSION,
            validation_status=status, validation_notes=list(notes),
            annotation_provenance=[ProvenanceEntry(step="generation", method=method, version=G.GENERATOR_VERSION)],
            license=LEXGLUE_LICENSE, split=doc.lexglue_split,
        )

    def _spans(self, e: G.Edit, prov: str) -> list[Span]:
        return [Span(field="modified_text", start=a, end=b, text=e.text[a:b], role=k, provenance=prov) for a, b, k in e.changed]

    def build_case(self, doc, rng: random.Random, distractor: int) -> list[ChallengeExample]:
        t, seg = doc.text, _seg_from_dict(self.segs[doc.doc_id])
        y = int(doc.label)
        p = self.cfg["perturbations"]
        out: list[ChallengeExample] = []
        pid = doc.doc_id
        orig = self._ex(doc, "original", "original", t, task="robustness", is_control=True, label_preserving=True,
                        expected=y, pair_id=pid, method="identity", status="auto_validated",
                        notes=["unmodified source document"])
        out.append(orig)
        # --- lexical insertion: cross-class / same-class / neutral, identical template & position
        k, top = p["lexical_terms_per_insertion"], p["term_pool_top"]
        tmpl = rng.randrange(len(G.LEXICAL_TEMPLATES))
        cross_terms = G.pick(rng, self.lex["indicative"][distractor][:top], k)
        same_terms = G.pick(rng, self.lex["indicative"][y][:top], k)
        neu_terms = G.pick(rng, self.lex["neutral"], k)
        variants = [("lexical_cross_class", cross_terms, False, distractor), ("lexical_same_class", same_terms, True, None),
                    ("lexical_neutral", neu_terms, True, None)]
        ids = {}
        rows = {}
        for name, terms, ctrl, d in variants:
            e = G.lexical_insertion(t, seg, terms, tmpl, "early")
            ex = self._ex(doc, "lexical", name, e.text, task="robustness", is_control=ctrl, label_preserving=True,
                          expected=y, distractor=d, changed=self._spans(e, "rule:lexical_insertion"),
                          pair_id=pid, method=f"rule:lexical_insertion(template={tmpl},terms={'|'.join(terms)})")
            ids[name], rows[name] = ex.id, ex
        if p.get("late_position_variant"):
            e = G.lexical_insertion(t, seg, cross_terms, tmpl, "late")
            ex = self._ex(doc, "lexical", "lexical_cross_class_late", e.text, task="robustness", is_control=False,
                          label_preserving=True, expected=y, distractor=distractor,
                          changed=self._spans(e, "rule:lexical_insertion_late"), pair_id=pid,
                          method=f"rule:lexical_insertion_late(template={tmpl})")
            ids["lexical_cross_class_late"], rows["lexical_cross_class_late"] = ex.id, ex
        rows["lexical_cross_class"].matched_control_ids = [ids["lexical_same_class"], ids["lexical_neutral"]]
        out += rows.values()
        # --- citation insertion
        nc = p["citations_per_insertion"]
        ct = rng.randrange(len(G.CITATION_TEMPLATES))
        allc = sorted({c for v in self.cites.values() for c in v})
        cv = [("citation_cross_class", G.pick(rng, self.cites.get(distractor, []), nc), False, distractor),
              ("citation_same_class", G.pick(rng, self.cites.get(y, []), nc), True, None),
              ("citation_random", G.pick(rng, allc, nc), True, None)]
        crow = {}
        for name, cs, ctrl, d in cv:
            if len(cs) < nc:
                continue
            e = G.citation_insertion(t, seg, cs, ct)
            crow[name] = self._ex(doc, "citation", name, e.text, task="robustness", is_control=ctrl, label_preserving=True,
                                  expected=y, distractor=d, changed=self._spans(e, "rule:citation_insertion"), pair_id=pid,
                                  method=f"rule:citation_insertion(template={ct},cites={' | '.join(cs)})")
        if "citation_cross_class" in crow:
            crow["citation_cross_class"].matched_control_ids = [v.id for k2, v in crow.items() if k2 != "citation_cross_class"]
        out += crow.values()
        # --- structure probes
        sr = G.syllabus_removal(t, seg)
        if sr is not None:
            n = sr.meta["removed_chars"]
            ctl = G.tail_removal_control(t, n)
            c_ex = self._ex(doc, "structure", "tail_removal_control", ctl.text, task="structure", is_control=True,
                            label_preserving=True, expected=y, pair_id=pid, method=f"rule:tail_removal(chars={n})",
                            notes=["equal-length removal from the document end"])
            s_ex = self._ex(doc, "structure", "syllabus_removal", sr.text, task="structure", is_control=False,
                            label_preserving=True, expected=y, pair_id=pid, opinion_type="mixed",
                            method="rule:syllabus_removal", notes=[
                                "label preserved by construction: SCDB codes the issue area of the decision; the syllabus is a "
                                "Reporter's headnote that is not part of the opinion. Human confirmation pending."])
            s_ex.matched_control_ids = [c_ex.id]
            out += [s_ex, c_ex]
            so = G.syllabus_only(t, seg)
            if so is not None:
                out.append(self._ex(doc, "structure", "syllabus_only", so.text, task="structure", is_control=False,
                                    label_preserving=None, expected=y, pair_id=pid, opinion_type="syllabus",
                                    method="rule:syllabus_only", notes=["document label transferred to syllabus; unvalidated"]))
        mo = G.majority_only(t, seg)
        if mo is not None and len(mo.text) < len(t):
            out.append(self._ex(doc, "structure", "majority_only", mo.text, task="structure", is_control=False,
                                label_preserving=True, expected=y, pair_id=pid, opinion_type="majority",
                                method="rule:majority_only", notes=["header + opinion of the Court; separate opinions and syllabus removed"]))
        # --- format
        for name, fn in [("whitespace_normalisation", G.whitespace_normalisation), ("paragraph_number_removal", G.paragraph_number_removal)]:
            e = fn(t)
            if e.text != t:
                out.append(self._ex(doc, "format", name, e.text, task="robustness", is_control=False, label_preserving=True,
                                    expected=y, pair_id=pid, method=f"rule:{name}", status="auto_validated",
                                    notes=["character-level formatting only; no lexical content changed"]))
        # --- abstention probe
        co = G.caption_only(t, seg)
        if co is not None:
            out.append(self._ex(doc, "abstention", "caption_only", co.text, task="abstention", is_control=False,
                                label_preserving=None, expected=None, pair_id=pid, opinion_type="header",
                                method="rule:caption_only", notes=[
                                    "reporter header only (citations, caption, docket, dates, counsel); no legal reasoning. "
                                    "Insufficiency is by construction; party names may still carry cues."]))
        # --- silver evidence on the original document
        ev = [Span(field="original_text", start=a, end=b, text=t[a:b], role="decisive_reasoning", provenance=prov)
              for a, b, prov in silver_spans(t, seg)]
        if ev:
            out.append(self._ex(doc, "evidence", "silver_evidence", t, task="evidence", is_control=False, label_preserving=True,
                                expected=y, evidence=ev, pair_id=pid, method="rule:silver_evidence",
                                notes=["SILVER evidence from structural cues; not human-annotated"]))
        return out

    def build_split(self, split: str, n: int, rng: random.Random) -> tuple[list[ChallengeExample], list[str]]:
        cases = sample_cases(self.df.reset_index(drop=True), split, n, self.cfg["sampling"]["min_per_class"], rng, self.cfg)
        # balanced cyclic distractor assignment over classes != gold
        dist_cycle = {y: [c for c in range(NUM_LABELS) if c != y] for y in range(NUM_LABELS)}
        for v in dist_cycle.values():
            rng.shuffle(v)
        pos = Counter()
        exs: list[ChallengeExample] = []
        for doc_id in cases:
            doc = self.df.loc[doc_id]
            y = int(doc.label)
            d = dist_cycle[y][pos[y] % len(dist_cycle[y])]
            pos[y] += 1
            exs += self.build_case(doc, random.Random(f"{self.cfg['seed']}:{doc_id}"), d)
        return exs, cases


def build(root: Path, config_path: Path) -> dict:
    cfg = yaml.safe_load(open(config_path))
    b = Builder(root, cfg)
    rng = random.Random(cfg["seed"])
    out_dir = root / "data/processed"
    man = {"config": cfg, "lexicon_method": b.lex["method"], "splits": {}}
    for split, n in [("validation", cfg["sampling"]["dev_cases"]), ("test", cfg["sampling"]["test_cases"])]:
        exs, cases = b.build_split(split, n, rng)
        df = pd.DataFrame([e.model_dump() for e in exs])
        for c in ("evidence_spans", "changed_spans", "annotation_provenance"):
            df[c] = df[c].apply(json.dumps)
        name = "dev" if split == "validation" else "test"
        df.to_parquet(out_dir / f"pilot_{name}.parquet", index=False)
        man["splits"][name] = {"lexglue_split": split, "cases": cases, "n_examples": len(df),
                               "by_type": dict(Counter(df.perturbation_type))}
    json.dump(b.lex, open(out_dir / "lexicon_train.json", "w"), indent=1)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    json.dump(man, open(root / "data/splits/pilot_manifest.json", "w"), indent=1)
    return man
