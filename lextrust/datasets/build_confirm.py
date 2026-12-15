"""Build the v0.2 held-out challenge set (generator 2.0.0) from LexGLUE test cases outside the v0.1 test set.

Differences from the frozen v0.1 pilot (lextrust/datasets/build_pilot.py, which is not modified):

* Cases: every eligible LexGLUE-test document that is NOT a source document of the v0.1 pilot-test set
  (the pilot cases were seen during exploratory analysis). No sampling: the whole remainder is used.
* Generators v2.0.0: Bluebook-style case-name casing, citations drawn least-used-first (BalancedSampler),
  an exact-length tail-removal control (pairs dropped if the snapped cut differs by more than 2%).
* New, position-matched structure probes that do not depend on the input budget:
  syllabus_swap_same / syllabus_swap_cross (the syllabus replaced, in place, by a length-matched prefix of a
  TRAIN-split syllabus of the same or of the distractor class), syllabus_to_own_majority (replaced by an
  equally long excerpt of the case's own majority opinion), and majority_span_swap_cross (an equally long
  span in the middle of the majority opinion replaced by a distractor-class TRAIN majority excerpt).
* Dose arms for the insertion probes (k = 4 and k = 16 lexical terms; 2 and 6 citations).

Everything that is sampled is seeded from the config seed and the document id.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from lextrust.constants import NUM_LABELS
from lextrust.datasets.build_pilot import Builder, _seg_from_dict
from lextrust.datasets.schema import ChallengeExample
from lextrust.perturbations import generators as G


def citation_pool_v2(scdb: pd.DataFrame, max_date: str) -> dict[int, list[str]]:
    dates = pd.to_datetime(scdb.dateDecision, format="%m/%d/%Y")
    sc = scdb[(dates <= pd.Timestamp(max_date)) & (scdb.usCite != "") & (scdb.issueArea != "")].drop_duplicates("caseId")
    out: dict[int, list[str]] = {}
    for r in sc.itertuples():
        out.setdefault(int(r.issueArea) - 1, []).append(G.format_citation_v2(r.caseName, r.usCite, int(r.dateDecision.split("/")[-1])))
    return {k: sorted(set(v)) for k, v in out.items()}


class ConfirmBuilder(Builder):
    def __init__(self, root: Path, cfg: dict):
        super().__init__(root, cfg)
        scdb = pd.read_csv(root / cfg["source"]["scdb_csv"], encoding="latin-1", dtype=str, keep_default_na=False)
        tr = self.df[self.df.lexglue_split == "train"]
        self.cites = citation_pool_v2(scdb, tr.decision_date.dropna().max())
        self.sampler = G.BalancedSampler(random.Random(f"{cfg['seed']}:citations"))
        self.donor_sampler = G.BalancedSampler(random.Random(f"{cfg['seed']}:donors"))
        # donor syllabi / majority opinions from TRAIN documents only (no test text is reused elsewhere)
        self.syllabi: dict[int, dict[str, str]] = {k: {} for k in range(NUM_LABELS)}
        self.majorities: dict[int, dict[str, str]] = {k: {} for k in range(NUM_LABELS)}
        ok = tr[(tr.segmentation_status == "ok") & tr.alignment_confidence.isin(["high", "medium"])]
        for d in ok.itertuples():
            seg = _seg_from_dict(self.segs[d.doc_id])
            s, m = seg.first("syllabus"), seg.first("majority")
            if s is not None and s.end - s.start > 500:
                self.syllabi[int(d.label)][d.doc_id] = d.text[s.start : s.end]
            if m is not None and m.end - m.start > 4000:
                self.majorities[int(d.label)][d.doc_id] = d.text[m.start : m.end]

    def _donor(self, pool: dict[str, str], need: int, tol: float = 0.05) -> tuple[str, str] | None:
        cands = sorted(k for k, v in pool.items() if len(v) >= need * (1 - tol))
        if not cands:
            return None
        k = self.donor_sampler.pick(cands, 1)[0]
        return k, pool[k]

    def build_case(self, doc, rng: random.Random, distractor: int) -> list[ChallengeExample]:
        t, seg = doc.text, _seg_from_dict(self.segs[doc.doc_id])
        y = int(doc.label)
        p = self.cfg["perturbations"]
        pid = doc.doc_id
        out = [self._ex(doc, "original", "original", t, task="robustness", is_control=True, label_preserving=True,
                        expected=y, pair_id=pid, method="identity", status="auto_validated",
                        notes=["unmodified source document"])]
        tmpl = rng.randrange(len(G.LEXICAL_TEMPLATES))
        top = p["term_pool_top"]
        for k in p["lexical_doses"]:
            pool_top = max(top, k)
            cross = G.pick(rng, self.lex["indicative"][distractor][:pool_top], k)
            same = G.pick(rng, self.lex["indicative"][y][:pool_top], k)
            neu = G.pick(rng, self.lex["neutral"], k)
            rows = {}
            for name, terms, ctrl, d in [(f"lexical_cross_class_k{k}", cross, False, distractor),
                                         (f"lexical_same_class_k{k}", same, True, None),
                                         (f"lexical_neutral_k{k}", neu, True, None)]:
                e = G.lexical_insertion(t, seg, terms, tmpl, "early")
                rows[name] = self._ex(doc, "lexical", name, e.text, task="robustness", is_control=ctrl,
                                      label_preserving=True, expected=y, distractor=d,
                                      changed=self._spans(e, "rule:lexical_insertion"), pair_id=pid,
                                      method=f"rule:lexical_insertion(template={tmpl},k={k},terms={'|'.join(terms)})")
            rows[f"lexical_cross_class_k{k}"].matched_control_ids = [v.id for n, v in rows.items() if "cross" not in n]
            out += rows.values()
        ct = rng.randrange(len(G.CITATION_TEMPLATES))
        allc = sorted({c for v in self.cites.values() for c in v})
        for k in p["citation_doses"]:
            crow = {}
            for name, pool, ctrl, d in [(f"citation_cross_class_k{k}", self.cites.get(distractor, []), False, distractor),
                                        (f"citation_same_class_k{k}", self.cites.get(y, []), True, None),
                                        (f"citation_random_k{k}", allc, True, None)]:
                cs = self.sampler.pick(pool, k)
                if len(cs) < k:
                    continue
                e = G.citation_insertion(t, seg, cs, ct)
                crow[name] = self._ex(doc, "citation", name, e.text, task="robustness", is_control=ctrl,
                                      label_preserving=True, expected=y, distractor=d,
                                      changed=self._spans(e, "rule:citation_insertion"), pair_id=pid,
                                      method=f"rule:citation_insertion(template={ct},k={k},cites={' | '.join(cs)})")
            if f"citation_cross_class_k{k}" in crow:
                crow[f"citation_cross_class_k{k}"].matched_control_ids = [v.id for n, v in crow.items() if "cross" not in n]
            out += crow.values()
        # --- structure: replication with exact-length control
        sr = G.syllabus_removal(t, seg)
        if sr is not None:
            n = sr.meta["removed_chars"]
            ctl = G.tail_removal_control_v2(t, n)
            if ctl is not None:
                c_ex = self._ex(doc, "structure", "tail_removal_control_exact", ctl.text, task="structure", is_control=True,
                                label_preserving=True, expected=y, pair_id=pid,
                                method=f"rule:tail_removal_v2(chars={n},excess={ctl.meta['length_excess']})",
                                notes=["equal-length (|excess| <= 2%) removal from the document end"])
                s_ex = self._ex(doc, "structure", "syllabus_removal", sr.text, task="structure", is_control=False,
                                label_preserving=True, expected=y, pair_id=pid, opinion_type="mixed",
                                method="rule:syllabus_removal",
                                notes=["label preserved by construction (syllabus is not part of the opinion); human confirmation pending"])
                s_ex.matched_control_ids = [c_ex.id]
                out += [s_ex, c_ex]
            # --- position-matched swaps at the syllabus position
            rows = {}
            for name, cls in [("syllabus_swap_same", y), ("syllabus_swap_cross", distractor)]:
                pool = {k2: v for k2, v in self.syllabi[cls].items() if k2 != doc.doc_id}
                dn = self._donor(pool, n)
                e = G.syllabus_swap(t, seg, dn[1]) if dn else None
                if e is None:
                    continue
                rows[name] = self._ex(doc, "structure", name, e.text, task="structure", is_control=name.endswith("same"),
                                      label_preserving=None, expected=y,
                                      distractor=distractor if name.endswith("cross") else None,
                                      changed=self._spans(e, f"rule:{name}"), pair_id=pid, opinion_type="mixed",
                                      method=f"rule:{name}(donor={dn[0]},chars={n})",
                                      notes=["DIAGNOSTIC probe: chimeric document (another case's syllabus, same position "
                                             "and length). Measures reliance on syllabus content; not a label-preservation claim."])
            e = G.syllabus_to_own_majority(t, seg)
            if e is not None:
                rows["syllabus_to_own_majority"] = self._ex(
                    doc, "structure", "syllabus_to_own_majority", e.text, task="structure", is_control=True,
                    label_preserving=True, expected=y, changed=self._spans(e, "rule:syllabus_to_own_majority"), pair_id=pid,
                    opinion_type="mixed", method=f"rule:syllabus_to_own_majority(chars={n})",
                    notes=["syllabus replaced in place by an equally long excerpt of the same case's majority opinion"])
            pool = {k2: v for k2, v in self.majorities[distractor].items() if k2 != doc.doc_id}
            dn = self._donor(pool, n)
            e = G.majority_span_swap(t, seg, dn[1], n) if dn else None
            if e is not None:
                rows["majority_span_swap_cross"] = self._ex(
                    doc, "structure", "majority_span_swap_cross", e.text, task="structure", is_control=False,
                    label_preserving=None, expected=y, distractor=distractor, changed=self._spans(e, "rule:majority_span_swap"),
                    pair_id=pid, opinion_type="mixed", method=f"rule:majority_span_swap_cross(donor={dn[0]},chars={n})",
                    notes=["DIAGNOSTIC probe: an equally long span in the middle of the majority opinion replaced by "
                           "distractor-class opinion text (share-matched comparison for syllabus_swap_cross)"])
            if "syllabus_swap_cross" in rows:
                rows["syllabus_swap_cross"].matched_control_ids = [v.id for k2, v in rows.items() if k2 != "syllabus_swap_cross"]
            out += rows.values()
        for ex in out:
            ex.generator_version = G.GENERATOR_VERSION_V2
            for prov in ex.annotation_provenance:
                prov.version = G.GENERATOR_VERSION_V2
        return out


def build(root: Path, config_path: Path) -> dict:
    cfg = yaml.safe_load(open(config_path))
    b = ConfirmBuilder(root, cfg)
    pilot_cases = set(json.load(open(root / cfg["exclude_manifest"]))["splits"]["test"]["cases"])
    s = cfg["sampling"]
    df = b.df
    pool = df[(df.lexglue_split == "test") & df.alignment_confidence.isin(s["require_alignment"])
              & (df.segmentation_status == s["require_segmentation"])
              & ~df.quality_flags.fillna("").str.contains("|".join(s["exclude_quality_flags"]))
              & ~df.doc_id.isin(pilot_cases)]
    cases = sorted(pool.doc_id)
    rng = random.Random(cfg["seed"])
    # distractor classes need adequate TRAIN support: their indicative lexicon and citation pool are estimated
    # from train documents (v0.1 used Miscellaneous, 3 train documents / 3 citable precedents, as a distractor)
    support = df[df.lexglue_split == "train"].label.value_counts()
    eligible = [c for c in range(NUM_LABELS) if support.get(c, 0) >= cfg["min_distractor_train_support"]]
    dist_cycle = {y: [c for c in eligible if c != y] for y in range(NUM_LABELS)}
    for v in dist_cycle.values():
        rng.shuffle(v)
    pos: Counter = Counter()
    exs: list[ChallengeExample] = []
    for doc_id in cases:
        doc = df.loc[doc_id]
        y = int(doc.label)
        d = dist_cycle[y][pos[y] % len(dist_cycle[y])]
        pos[y] += 1
        exs += b.build_case(doc, random.Random(f"{cfg['seed']}:{doc_id}"), d)
    out = pd.DataFrame([e.model_dump() for e in exs])
    for c in ("evidence_spans", "changed_spans", "annotation_provenance"):
        out[c] = out[c].apply(json.dumps)
    od = root / "data/processed"
    out.to_parquet(od / "confirm_test.parquet", index=False)
    man = {"config": cfg, "cases": cases, "n_cases": len(cases), "n_examples": len(out),
           "by_type": dict(Counter(out.perturbation_type)), "excluded_pilot_cases": len(pilot_cases),
           "citation_max_reuse": b.sampler.max_reuse(), "donor_max_reuse": b.donor_sampler.max_reuse(),
           "distinct_citations_used": len(b.sampler.uses), "eligible_distractor_classes": eligible}
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    json.dump(man, open(root / "data/splits/confirm_manifest.json", "w"), indent=1)
    return man
