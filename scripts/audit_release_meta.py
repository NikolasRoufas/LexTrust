"""Write reports/license_audit.json and reports/annotation_audit.json from the built release (or pilot) sets."""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust import constants as C  # noqa: E402

models = yaml.safe_load(open(ROOT / "configs/models.yaml"))
lic = {
    "generated_by": "scripts/audit_release_meta.py",
    "components": [
        {"component": "Opinion texts (LexGLUE-SCOTUS)", "source": f"{C.LEXGLUE_DATASET}/{C.LEXGLUE_CONFIG}@{C.LEXGLUE_REVISION}",
         "upstream_license": "CC-BY-4.0 (Hugging Face dataset card, checked 2026-12-14)",
         "underlying_status": "U.S. Supreme Court opinions and Reporter's syllabi are works of the U.S. Government (17 U.S.C. 105)",
         "redistributed_in_release": True, "release_license": "CC-BY-4.0, with attribution to LexGLUE (Chalkidis et al., 2022)"},
        {"component": "Issue-area labels", "source": "LexGLUE (derived from SCDB issueArea)", "upstream_license": "CC-BY-4.0 as distributed by LexGLUE",
         "redistributed_in_release": True, "release_license": "CC-BY-4.0"},
        {"component": "SCDB metadata (case id, decision date, citations, docket, case names)", "source": f"{C.SCDB_RELEASE} ({C.SCDB_CSV_NAME})",
         "upstream_license": "none stated; SCDB requests citation",
         "redistributed_in_release": "identifiers and factual fields only (scdb_case_id, decision_date, U.S. citation); "
                                     "authentic case names + U.S. citations appear inside inserted citation sentences",
         "full_database_redistributed": False, "how_to_obtain": "`lextrust download` fetches the CSV from scdb.la.psu.edu and verifies its SHA-256",
         "required_citation": C.SCDB_CITATION,
         "risk": "low: factual identifiers; no explicit redistribution grant, so the full SCDB is not mirrored"},
        {"component": "LexTrust challenge items, spans, generators, annotations", "source": "this work",
         "release_license": "CC-BY-4.0 (data); code MIT", "redistributed_in_release": True},
    ],
    "models_not_redistributed": {
        **{k: {"hf": v["hf"], "revision": v.get("revision"), "license": v.get("license")}
           for k, v in models["encoders"].items()},
        "legalbert_and_legalsenn_backbone": {"hf": "nlpaueb/legal-bert-base-uncased", "license": "cc-by-sa-4.0",
                                             "note": "fine-tuned LegalBERT / LegalSENN checkpoints are NOT released; a "
                                                     "release of them would have to be CC-BY-SA-4.0"},
    },
    "verification": {
        "date": "2026-12-14",
        "huggingface_api": "licenses of coastalcph/lex_glue and of all six model repositories read from the Hugging Face API tags",
        "scdb_pages_checked": ["https://scdb.la.psu.edu/", "https://scdb.la.psu.edu/how-to-cite-us/",
                               "https://scdb.la.psu.edu/data/", "https://scdb.la.psu.edu/data/2026-release-01/"],
        "scdb_finding": "no licence or terms of use stated on these pages; citation with the exact release is requested",
        "not_legal_advice": "This audit records publicly stated licences; it is not a legal opinion.",
    },
    "predictions_and_results": "model outputs (probabilities) and aggregate results are released under CC-BY-4.0",
    "model_weights_redistributed": False,
    "blanket_license_conflict": "none: data CC-BY-4.0 is compatible with the LexGLUE licence; SCDB is not relicensed",
}
DATASET = "release" if (ROOT / "data/processed/release_test.parquet").exists() else "pilot"
ann = {"generated_by": "scripts/audit_release_meta.py", "dataset": DATASET, "sets": {}}
for name in ("dev", "test"):
    p = pd.read_parquet(ROOT / f"data/processed/{DATASET}_{name}.parquet", columns=["perturbation_type", "validation_status", "human_verified",
                                                                                "generation_method", "evidence_spans", "task"])
    prov = Counter()
    for s in p.evidence_spans:
        for sp in json.loads(s):
            prov[sp["provenance"]] += 1
    ann["sets"][name] = {
        "n": len(p), "validation_status": dict(Counter(p.validation_status)),
        "validation_status_by_type": {t: dict(Counter(g.validation_status)) for t, g in p.groupby("perturbation_type")},
        "human_verified": int(p.human_verified.sum()), "evidence_span_provenance": dict(prov),
        "llm_generated_items": int(p.generation_method.str.contains("llm", case=False).sum()),
    }
ann["tiers"] = {
    "candidate": "rule-generated, structurally validated (schema, offsets), label preservation NOT verified by a person",
    "auto_validated": "label preservation follows from construction (identity, whitespace, paragraph-number removal)",
    "human_annotated": "0 items: no annotators have taken part yet",
    "adjudicated_gold": "0 items",
}
ann["human_annotation_status"] = "PENDING: requires two annotators with legal training and an adjudicator"
ann["inter_annotator_agreement"] = "not computed (no human annotations)"
ann["silver_evidence_note"] = ("evidence spans are rule-extracted (syllabus holding; question-presented and holding sentences "
                              "of the opinion of the Court); experimental silver, not gold, not reviewed")
ann["ai_screening"] = ("an AI-assisted screen of an earlier annotation sample (320 items of the pilot version) informed the "
                       "generator and extractor corrections; it is not human validation and is not transferred to any "
                       "release item")
ann["counterfactual_track"] = "no counterfactual (label-changing) items in this release"
ann["human_validation"] = "PENDING"
json.dump(lic, open(ROOT / "reports/license_audit.json", "w"), indent=1)
json.dump(ann, open(ROOT / "reports/annotation_audit.json", "w"), indent=1)
print(json.dumps(ann["sets"]["test"]["validation_status"]), ann["sets"]["test"]["evidence_span_provenance"])
