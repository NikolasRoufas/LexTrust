"""Build the LexTrust 0.1.0 release sets from the pilot cases with the corrected generators.

The release keeps the pilot's sampled cases, splits, distractor classes, lexical terms and citations (the per-case
random stream is replayed in the same order), and changes only how text is edited and evidence is extracted:

* segmentation v2 (separate-opinion headings such as "Souter, J., concurring");
* generator v3 (admissible insertion points, neutral templates, majority-only without residual headings,
  length-matched tail control, synthetic spans marked);
* extractor v2 (complete sentences; syllabus and opinion provenance kept apart).

Items that cannot be generated under the v3 rules are omitted and counted in the manifest. The frozen pilot
files are not touched. No validation is transferred: every edited item is ``candidate``.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from lextrust.annotations.silver import EXTRACTOR_VERSION_V2, silver_spans_v2
from lextrust.constants import SCHEMA_VERSION_RELEASE
from lextrust.datasets.build_pilot import Builder
from lextrust.datasets.schema import ChallengeExample, ProvenanceEntry, Span
from lextrust.perturbations import generators as G
from lextrust.preprocessing.segment import segment_document_v2

V = G.GENERATOR_VERSION_V3


class ReleaseBuilder(Builder):
    def __init__(self, root: Path, cfg: dict):
        super().__init__(root, cfg)
        self.skipped: Counter = Counter()

    def _id(self, family: str) -> str:
        # distinct namespace from the frozen pilot ids (lextrust-scotus-<family>-NNNNNN)
        self.counter[family] += 1
        return f"lextrust-scotus-v010_{family}-{self.counter[family]:06d}"

    def _ex(self, *args, **kw) -> ChallengeExample:
        ex = super()._ex(*args, **kw)
        ex.schema_version = SCHEMA_VERSION_RELEASE
        ex.generator_version = V
        ex.annotation_provenance = [ProvenanceEntry(step="generation", method=ex.generation_method, version=V)]
        return ex

    def _spans(self, e: G.Edit, prov: str) -> list[Span]:
        return [Span(field="modified_text", start=a, end=b, text=e.text[a:b], role=k, provenance=prov)
                for a, b, k in e.changed]

    def build_case(self, doc, rng: random.Random, distractor: int) -> list[ChallengeExample]:
        t = doc.text
        seg = segment_document_v2(t)
        y = int(doc.label)
        p = self.cfg["perturbations"]
        pid = doc.doc_id
        out = [self._ex(doc, "original", "original", t, task="robustness", is_control=True, label_preserving=True,
                        expected=y, pair_id=pid, method="identity", status="auto_validated",
                        notes=["unmodified source document"])]
        # lexical insertion: random draws in the pilot order, so terms and template index match the pilot
        k, top = p["lexical_terms_per_insertion"], p["term_pool_top"]
        tmpl = rng.randrange(len(G.LEXICAL_TEMPLATES))
        cross_terms = G.pick(rng, self.lex["indicative"][distractor][:top], k)
        same_terms = G.pick(rng, self.lex["indicative"][y][:top], k)
        neu_terms = G.pick(rng, self.lex["neutral"], k)
        rows: dict[str, ChallengeExample] = {}
        for name, terms, ctrl, d, pos in [("lexical_cross_class", cross_terms, False, distractor, "early"),
                                          ("lexical_same_class", same_terms, True, None, "early"),
                                          ("lexical_neutral", neu_terms, True, None, "early"),
                                          ("lexical_cross_class_late", cross_terms, False, distractor, "late")]:
            if pos == "late" and not p.get("late_position_variant"):
                continue
            e = G.lexical_insertion_v3(t, seg, terms, tmpl, pos)
            if e is None:
                self.skipped[f"{name}:no_admissible_position"] += 1
                continue
            rows[name] = self._ex(
                doc, "lexical", name, e.text, task="robustness", is_control=ctrl, label_preserving=True, expected=y,
                distractor=d, changed=self._spans(e, f"rule:v3:lexical_insertion_{pos}"), pair_id=pid,
                method=f"rule:v3:lexical_insertion(position={pos},template={tmpl},terms={'|'.join(terms)})",
                notes=["contains one synthetic sentence (changed_spans, role inserted_synthetic)"])
        if "lexical_cross_class" in rows:
            rows["lexical_cross_class"].matched_control_ids = [
                rows[n].id for n in ("lexical_same_class", "lexical_neutral") if n in rows]
        out += rows.values()
        # citation insertion
        nc = p["citations_per_insertion"]
        ct = rng.randrange(len(G.CITATION_TEMPLATES))
        allc = sorted({c for v in self.cites.values() for c in v})
        crow: dict[str, ChallengeExample] = {}
        for name, cs, ctrl, d in [("citation_cross_class", G.pick(rng, self.cites.get(distractor, []), nc), False, distractor),
                                  ("citation_same_class", G.pick(rng, self.cites.get(y, []), nc), True, None),
                                  ("citation_random", G.pick(rng, allc, nc), True, None)]:
            if len(cs) < nc:
                continue
            e = G.citation_insertion_v3(t, seg, cs, ct)
            if e is None:
                self.skipped[f"{name}:no_admissible_position"] += 1
                continue
            crow[name] = self._ex(
                doc, "citation", name, e.text, task="robustness", is_control=ctrl, label_preserving=True, expected=y,
                distractor=d, changed=self._spans(e, "rule:v3:citation_insertion"), pair_id=pid,
                method=f"rule:v3:citation_insertion(template={ct},cites={' | '.join(cs)})",
                notes=["contains one synthetic sentence citing authentic SCDB cases (changed_spans)"])
        if "citation_cross_class" in crow:
            crow["citation_cross_class"].matched_control_ids = [v.id for n, v in crow.items() if n != "citation_cross_class"]
        out += crow.values()
        # structure probes
        sr = G.syllabus_removal(t, seg)
        if sr is not None:
            n = sr.meta["removed_chars"]
            ctl = G.tail_removal_control_v2(t, n)
            s_ex = self._ex(doc, "structure", "syllabus_removal", sr.text, task="structure", is_control=False,
                            label_preserving=True, expected=y, pair_id=pid, opinion_type="mixed",
                            method="rule:syllabus_removal", notes=[
                                "label preserved by construction: SCDB codes the issue area of the decision; the syllabus "
                                "is a Reporter's headnote that is not part of the opinion."])
            if ctl is not None:
                c_ex = self._ex(doc, "structure", "tail_removal_control", ctl.text, task="structure", is_control=True,
                                label_preserving=True, expected=y, pair_id=pid,
                                method=f"rule:v2:tail_removal(chars={n},excess={ctl.meta['length_excess']})",
                                notes=["length-matched removal from the document end (within 2%); controls for length, "
                                       "not for position or for what a truncated encoder sees"])
                s_ex.matched_control_ids = [c_ex.id]
                out += [s_ex, c_ex]
            else:
                self.skipped["tail_removal_control:length_not_matchable"] += 1
                out.append(s_ex)
            so = G.syllabus_only(t, seg)
            if so is not None:
                out.append(self._ex(doc, "structure", "syllabus_only", so.text, task="structure", is_control=False,
                                    label_preserving=None, expected=y, pair_id=pid, opinion_type="syllabus",
                                    method="rule:syllabus_only", notes=["document label transferred to the syllabus; unvalidated"]))
        mo = G.majority_only_v3(t)
        if mo is not None and len(mo.text) < len(t):
            out.append(self._ex(doc, "structure", "majority_only", mo.text, task="structure", is_control=False,
                                label_preserving=True, expected=y, pair_id=pid, opinion_type="majority",
                                method="rule:v3:majority_only", notes=[
                                    "header + opinion of the Court; syllabus, separate opinions and their headings removed"]))
        for name, fn in [("whitespace_normalisation", G.whitespace_normalisation),
                         ("paragraph_number_removal", G.paragraph_number_removal)]:
            e = fn(t)
            if e.text != t:
                out.append(self._ex(doc, "format", name, e.text, task="robustness", is_control=False, label_preserving=True,
                                    expected=y, pair_id=pid, method=f"rule:{name}", status="auto_validated",
                                    notes=["character-level formatting only; no lexical content changed"]))
        co = G.caption_only(t, seg)
        if co is not None:
            out.append(self._ex(doc, "abstention", "caption_only", co.text, task="abstention", is_control=False,
                                label_preserving=None, expected=None, pair_id=pid, opinion_type="header",
                                method="rule:caption_only", notes=[
                                    "reporter header only; no legal reasoning. Party names may still carry cues."]))
        ev = [Span(field="original_text", start=a, end=b, text=t[a:b], role="decisive_reasoning", provenance=prov)
              for a, b, prov in silver_spans_v2(t, seg)]
        if ev:
            out.append(self._ex(doc, "evidence", "silver_evidence", t, task="evidence", is_control=False,
                                label_preserving=True, expected=y, evidence=ev, pair_id=pid,
                                method=f"rule:v2:silver_evidence(extractor={EXTRACTOR_VERSION_V2})", notes=[
                                    "EXPERIMENTAL SILVER evidence from structural cues; rule-derived, not human-verified. "
                                    "rule:v2:syllabus_holding spans come from the Reporter's syllabus, which is not part "
                                    "of the opinion; rule:v2:opinion_* spans come from the opinion of the Court."]))
        else:
            self.skipped["silver_evidence:no_span"] += 1
        return out


def build(root: Path, config_path: Path) -> dict:
    cfg = yaml.safe_load(open(config_path))
    pilot_cfg = yaml.safe_load(open(root / cfg["base_config"]))
    pman = json.load(open(root / "data/splits/pilot_manifest.json"))
    b = ReleaseBuilder(root, pilot_cfg)
    out_dir = root / "data/processed"
    man = {"config": cfg, "base_config": pilot_cfg, "generator_version": V,
           "extractor_version": EXTRACTOR_VERSION_V2, "splits": {}}
    for name in ("dev", "test"):
        pilot = pd.read_parquet(out_dir / f"pilot_{name}.parquet", columns=["source_document_id", "perturbation_type",
                                                                              "distractor_label"])
        dist = (pilot[pilot.perturbation_type == "lexical_cross_class"].set_index("source_document_id")
                .distractor_label.astype(int).to_dict())
        b.skipped.clear()
        exs = []
        cases = pman["splits"][name]["cases"]
        for doc_id in cases:
            doc = b.df.loc[doc_id]
            exs += b.build_case(doc, random.Random(f"{pilot_cfg['seed']}:{doc_id}"), dist[doc_id])
        df = pd.DataFrame([e.model_dump() for e in exs])
        for c in ("evidence_spans", "changed_spans", "annotation_provenance"):
            df[c] = df[c].apply(json.dumps)
        df.to_parquet(out_dir / f"release_{name}.parquet", index=False)
        man["splits"][name] = {"lexglue_split": pman["splits"][name]["lexglue_split"], "cases": cases,
                               "n_examples": len(df), "by_type": dict(Counter(df.perturbation_type)),
                               "omitted": dict(b.skipped)}
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    json.dump(man, open(root / "data/splits/release_manifest.json", "w"), indent=1)
    return man
