"""Scorer 2.0: synthetic scenarios (the nine of the v0.2 review, re-specified) and regression tests for the
defects found in scorer 1.x. Each scenario has 220 edited items and 10 unmodified controls."""

import pandas as pd
import pytest

from lextrust.annotations.agreement import agreement_report, cohens_kappa, evidence_report

N_EDIT, N_CTRL = 220, 10


def key():
    rows = [{"item_key": f"A{i:04d}", "perturbation_type": "lexical_cross_class", "source_document_id": f"d{i // 2}"}
            for i in range(N_EDIT)]
    rows += [{"item_key": f"C{i:04d}", "perturbation_type": "original", "source_document_id": f"c{i}"} for i in range(N_CTRL)]
    return pd.DataFrame(rows)


def sheet(values: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({"item_key": list(values), "A_preserved": list(values.values())})


def ratings(edit_fn, ctrl="yes"):
    v = {f"A{i:04d}": edit_fn(i) for i in range(N_EDIT)}
    v.update({f"C{i:04d}": ctrl for i in range(N_CTRL)})
    return v


def mixed(i):            # 200 yes, 20 no: realistic and kappa-definable
    return "no" if i % 11 == 0 else "yes"


def run(a1, a2, adj=None, **kw):
    return agreement_report(sheet(a1), sheet(a2), None if adj is None else
                            pd.DataFrame({"item_key": list(adj), "adj_preserved": list(adj.values())}), key(), n_boot=200, **kw)


# ---- scenario 1 (review): 219 edits unsure, 1 yes, controls yes -> scorer 1.x PASS; must not pass
def test_s1_mostly_unsure_is_incomplete():
    a = ratings(lambda i: "yes" if i == 0 else "unsure")
    r = run(a, a)
    assert r["meets_validation_thresholds"] == "INCOMPLETE"
    assert r["adjudication"]["n_unresolved"] == 219 and r["adjudication"]["n_adjudicated_edited"] == 1


# ---- scenario 2 (review): 30 blanks -> blanks are unresolved, not silently dropped
def test_s2_blanks_counted_and_block():
    a = ratings(lambda i: "" if i < 30 else mixed(i))
    r = run(a, a)
    assert r["input_checks"]["annotator_1"]["blank"] == 30
    assert r["adjudication"]["n_unresolved"] == 30
    assert r["meets_validation_thresholds"] == "INCOMPLETE"


# ---- scenario 3 (review): both annotators always 'yes' -> kappa undefined, not 1.0
def test_s3_constant_ratings_kappa_undefined():
    a = ratings(lambda i: "yes")
    r = run(a, a)
    assert r["agreement"]["kappa"] is None and "undefined" in r["agreement"]["kappa_undefined_reason"]
    assert r["meets_validation_thresholds"] == "INCOMPLETE"


# ---- scenario 4 (review): 10 unresolved disagreements -> incomplete until adjudicated
def test_s4_unresolved_disagreements_block():
    a1 = ratings(mixed)
    a2 = dict(a1)
    for i in range(1, 11):
        a2[f"A{i:04d}"] = "no"
    r = run(a1, a2)
    assert r["adjudication"]["n_unresolved"] == 10
    assert r["meets_validation_thresholds"] == "INCOMPLETE"
    adj = {f"A{i:04d}": "yes" for i in range(1, 11)}
    r2 = run(a1, a2, adj)
    assert r2["adjudication"]["n_unresolved"] == 0 and r2["adjudication"]["by_route"]["adjudicator"] == 10
    assert r2["meets_validation_thresholds"] == "YES"


# ---- scenario 5 (review): 20 invalid values -> reported, result incomplete
def test_s5_invalid_values_block():
    a1 = ratings(mixed)
    a2 = dict(a1)
    for i in range(20):
        a2[f"A{i:04d}"] = "maybe"
    r = run(a1, a2)
    assert len(r["input_checks"]["annotator_2"]["invalid_values"]) == 20
    assert r["meets_validation_thresholds"] == "INCOMPLETE"


# ---- scenario 6: controls never count toward kappa or the 200-item threshold
def test_s6_controls_excluded():
    a = ratings(mixed)
    r = run(a, a)
    assert r["agreement"]["n_edited_rated_by_both"] == N_EDIT
    assert r["adjudication"]["n_adjudicated_edited"] == N_EDIT
    assert r["controls"]["n"] == N_CTRL and r["controls"]["annotator_1"] == {"yes": N_CTRL}
    # only 190 edited + 10 controls decided: below 200 edited -> NO
    b = ratings(lambda i: mixed(i) if i < 190 else "")
    r2 = run(b, b, {f"A{i:04d}": "unclear" for i in range(190, N_EDIT)})
    assert r2["adjudication"]["n_adjudicated_edited"] == 190
    assert r2["meets_validation_thresholds"] == "NO"
    assert any("< 200" in x for x in r2["reasons"])


# ---- scenario 7: duplicate and unknown keys are reported and block
def test_s7_duplicate_and_unknown_keys():
    a = ratings(mixed)
    df = sheet(a)
    df = pd.concat([df, pd.DataFrame({"item_key": ["A0005", "Z9999"], "A_preserved": ["no", "yes"]})])
    r = agreement_report(df, sheet(a), None, key(), n_boot=200)
    q = r["input_checks"]["annotator_1"]
    assert q["duplicate_keys"] == ["A0005"] and q["unknown_keys"] == ["Z9999"]
    assert r["meets_validation_thresholds"] == "INCOMPLETE"


# ---- scenario 8: adjudication may not override items both annotators agreed on
def test_s8_adjudication_does_not_override_agreement():
    a = ratings(mixed)
    r = run(a, a, {"A0001": "no"})
    assert r["adjudication"]["adjudication_entries_ignored_on_agreed_items"] == ["A0001"]
    assert r["preservation"]["n_yes"] == sum(mixed(i) == "yes" for i in range(N_EDIT))


# ---- scenario 9: preservation below 0.9 fails with a clear reason; intervals present
def test_s9_low_preservation_fails():
    a = ratings(lambda i: "no" if i % 5 == 0 else "yes")     # 80% preserved
    r = run(a, a)
    assert r["meets_validation_thresholds"] == "NO"
    p = r["preservation"]
    assert p["rate"] == 0.8 and p["wilson_95"][0] < 0.8 < p["wilson_95"][1]
    assert p["case_bootstrap_95"] is not None and p["n_source_opinions"] == N_EDIT // 2


# ---- regression: kappa
def test_kappa_values():
    assert cohens_kappa([], []) == (None, "no items rated by both annotators")
    k, why = cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "no", "yes"])
    assert why is None and k == pytest.approx(0.0)
    k, _ = cohens_kappa(["yes", "no"] * 10, ["yes", "no"] * 10)
    assert k == pytest.approx(1.0)


def test_unsure_reported_separately():
    a1 = ratings(mixed)
    a2 = dict(a1)
    a2["A0002"] = "unsure"
    r = run(a1, a2)
    assert r["agreement"]["unsure_ratings"] == {"annotator_1": 0, "annotator_2": 1}
    assert r["adjudication"]["n_unresolved"] == 1


def test_task_b_report():
    b = pd.DataFrame({"item_key": ["B1", "B2", "B3"], "B_decisive": ["yes", "partial", "no"]})
    r = evidence_report(b, b)
    assert r["n_rated_by_both"] == 3 and r["kappa"] == 1.0
