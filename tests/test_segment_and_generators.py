import random

from lextrust.annotations.silver import silver_spans
from lextrust.perturbations import generators as G
from lextrust.preprocessing.segment import segment_document

DOC = ("502 U.S. 314\nX v. Y.\nNo. 1.\nDecided Jan. 15, 1992.\n\nSyllabus\nRespondent did things in a long "
       "first paragraph that keeps going for a while to exceed the minimum offset of two hundred characters "
       "required before insertion happens, so we add more words here and here and here and here.\n"
       "Held: The statute does not apply. Pp. 1-5.\n"
       "REHNQUIST, C.J., delivered the opinion of the Court.\n\n"
       "Justice SCALIA delivered the opinion of the Court.\nThe question presented is whether the statute applies to aliens.\n"
       "More reasoning.\nJustice STEVENS, dissenting.\nI disagree.\n")


def test_segmentation_parts():
    s = segment_document(DOC)
    kinds = [x.kind for x in s.segments]
    assert s.status == "ok" and kinds == ["header", "syllabus", "majority", "dissent"]
    maj = s.first("majority")
    assert DOC[maj.start:].lstrip().startswith("Justice SCALIA delivered")


def test_lexical_insertion_offsets_and_controls_match():
    s = segment_document(DOC)
    a = G.lexical_insertion(DOC, s, ["tax", "lien", "income", "revenue"], 0)
    b = G.lexical_insertion(DOC, s, ["shared", "wise", "ignore", "nowhere"], 0)
    (st, en, _), = a.changed
    assert a.text[st:en].startswith("(The briefs") and "tax, lien, income, and revenue" in a.text[st:en]
    assert a.meta["position"] == b.meta["position"]
    assert a.text.replace(a.text[st:en], "") == DOC[: a.meta["position"]] + "\n\n" + DOC[a.meta["position"]:]


def test_structure_probes():
    s = segment_document(DOC)
    r = G.syllabus_removal(DOC, s)
    assert "Syllabus" not in r.text and "Held:" not in r.text and "Justice SCALIA" in r.text
    c = G.tail_removal_control(DOC, r.meta["removed_chars"])
    assert c.text and len(DOC) - len(c.text) >= 0
    m = G.majority_only(DOC, s)
    assert "dissenting" not in m.text and "Syllabus" not in m.text
    assert G.caption_only(DOC, s).text.startswith("502 U.S. 314")


def test_silver_spans():
    s = segment_document(DOC)
    sp = silver_spans(DOC, s)
    provs = [p for _, _, p in sp]
    assert "rule:syllabus_held_paragraph" in provs and "rule:question_presented_sentence" in provs
    for a, b, p in sp:
        if p.endswith("question_presented_sentence"):
            assert DOC[a:b].startswith("The question presented is whether")


def test_case_name_and_pick():
    assert G.short_case_name("UNITED STATES v. HOWARD P. FOLEY CO., INC.") == "United States v. Howard P. Foley Co."
    assert G.short_case_name("GRANVILLE-SMITH v. GRANVILLE-SMITH") == "Granville-Smith v. Granville-Smith"
    assert len(G.pick(random.Random(0), list(range(10)), 3)) == 3
