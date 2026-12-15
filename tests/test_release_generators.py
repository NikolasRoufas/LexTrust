"""Regression tests for segmentation v2, the legal sentence splitter, extractor v2 and generator 3.0.0, built
from the failure patterns found when the v0.2 annotation sample was screened (texts are constructed)."""

from lextrust.annotations.silver import held_passage_v2, question_presented_v2, silver_spans_v2
from lextrust.perturbations import generators as G
from lextrust.preprocessing.segment import Segment, Segmentation, segment_document_v2
from lextrust.preprocessing.sentences import ends_sentence, sentence_spans

FILLER = ("The respondent argued that the statute did not reach the conduct at issue, and the lower courts agreed "
          "with that reading after a full hearing on the merits of the dispute. ")


def seg_of(text, parts):
    return Segmentation("ok", [Segment(k, text.index(a), text.index(b) + len(b) if b else len(text)) for k, a, b in parts])


def test_sentences_protect_abbreviations_and_citations():
    t = ("It is a crime under 18 U.S.C. § 844(i) to damage property. See Smith v. Jones, 517 U.S. 370, 372 (1996). "
         "Department of Justice v. Reporters Comm. for Freedom of Press, 489 U. S. 749, held so. Id., at 5.")
    got = [t[a:b] for a, b in sentence_spans(t)]
    assert got == ["It is a crime under 18 U.S.C. § 844(i) to damage property.",
                   "See Smith v. Jones, 517 U.S. 370, 372 (1996).",
                   "Department of Justice v. Reporters Comm. for Freedom of Press, 489 U. S. 749, held so.",
                   "Id., at 5."]


def test_case_name_split_across_lines_is_not_a_boundary():
    t = "is too narrow an interpretation of Department of Justice v. \nReporters Comm. for Freedom of Press."
    assert not ends_sentence(t, t.index("v. ") + 2)


def test_parenthetical_without_period_is_not_sentence_final():
    t = 'Singer, Sutherland on Statutes § 46:06 ("different terms imply different meanings")\n\nNext.'
    assert not ends_sentence(t, t.index("\n"))


def test_held_skips_empty_heading_and_takes_numbered_holding():
    t = ("CAPTION v. OTHER\nSyllabus\nThe Ninth Circuit affirmed.\n\nHeld:\n\n1. FOIA recognizes surviving family "
         "members' right to personal privacy with respect to death-scene images. Pp. 164-171.\n\n2. The second "
         "holding is separate.\n\nOpinion of the Court\nJUSTICE KENNEDY delivered the opinion of the Court.\n" + FILLER)
    seg = seg_of(t, [("header", "CAPTION", "Syllabus"), ("syllabus", "Syllabus", "is separate.\n\n"),
                     ("majority", "Opinion of the Court", None)])
    a, b = held_passage_v2(t, seg)
    assert t[a:b] == ("1. FOIA recognizes surviving family members' right to personal privacy with respect to "
                      "death-scene images.")


def test_held_rejects_disposition_only():
    t = ("CAPTION\nSyllabus\nHeld: The judgment is reversed, and the case is remanded.\n931 F.2d 262 reversed.\n"
         "Opinion\n" + FILLER)
    seg = seg_of(t, [("header", "CAPTION", "Syllabus"), ("syllabus", "Syllabus", "reversed.\n"),
                     ("majority", "Opinion\n", None)])
    assert held_passage_v2(t, seg) is None


def test_held_cuts_spliced_page_reference():
    t = ("CAPTION\nSyllabus\nHeld: The construction of a patent is exclusively within the province of the court. "
         "Pp. 1389-1396.SC2S(a) The Seventh Amendment question.\nOpinion\n" + FILLER)
    seg = seg_of(t, [("header", "CAPTION", "Syllabus"), ("syllabus", "Syllabus", "question.\n"), ("majority", "Opinion\n", None)])
    a, b = held_passage_v2(t, seg)
    assert t[a:b] == "The construction of a patent is exclusively within the province of the court."


def test_question_presented_skips_vague_certiorari_sentence():
    t = ("CAPTION\nOpinion\nWe granted certiorari to resolve a conflict among the Courts of Appeals. " + FILLER +
         "The question presented is whether a federal prisoner must exhaust the internal grievance procedure "
         "before bringing a suit for money damages only.\n" + FILLER)
    seg = seg_of(t, [("header", "CAPTION", "Opinion"), ("majority", "Opinion", None)])
    a, b = question_presented_v2(t, seg)
    assert t[a:b].startswith("The question presented is whether a federal prisoner")
    assert all(t[x:y] == t[x:y].strip() for x, y, _ in silver_spans_v2(t, seg))


def test_segmentation_v2_finds_short_form_separate_opinion_headings():
    t = ("HEADER\nJUSTICE THOMAS delivered the opinion of the Court.\n" + FILLER * 3 +
         "\nIt is so ordered.\n\nSouter, J., concurring\nI join the opinion.\n")
    seg = segment_document_v2(t)
    assert seg.status == "ok" and [s.kind for s in seg.segments] == ["header", "majority", "concurrence"]
    mo = G.majority_only_v3(t)
    assert mo is not None and "concurring" not in mo.text and mo.text.rstrip().endswith("It is so ordered.")


def _doc(caption_extra=""):
    return ("Cite as: 577 U. S. ____ (2016)\nPer Curiam\nNOTICE: This opinion is subject to formal revision before "
            "publication in the\npreliminary print of the United States Reports. Readers are requested to\nnotify the "
            "Reporter of Decisions.\nSUPREME COURT OF THE UNITED STATES\nON PETITION FOR WRIT OF CERTIORARI TO THE "
            "UNITED STATES COURT OF APPEALS FOR THE FIFTH CIRCUIT\n" + caption_extra + "PER CURIAM.\n" + FILLER + "\n\n"
            + FILLER + FILLER + "\n\nThe judgment of the Court of Appeals is reversed.\n\nIt is so ordered.\n\n"
            "1 A footnote that discusses the record at some length and ends with a full stop.\n")


def test_insertion_never_in_caption_notice_or_after_order():
    t = _doc()
    seg = Segmentation("ok", [Segment("header", 0, t.index("PER CURIAM.")), Segment("majority", t.index("PER CURIAM."), len(t))])
    for pos in ("early", "late"):
        p = G.insertion_point_v3(t, seg, position=pos)
        assert p is not None
        assert p > t.index("PER CURIAM.")
        assert p < t.index("The judgment of the Court of Appeals is reversed.")
        assert t[:p].rstrip().endswith("merits of the dispute.")


def test_v3_templates_are_neutral_and_marked_synthetic():
    t = _doc()
    seg = Segmentation("ok", [Segment("header", 0, t.index("PER CURIAM.")), Segment("majority", t.index("PER CURIAM."), len(t))])
    e = G.lexical_insertion_v3(t, seg, ["tax", "income"], 0)
    (a, b, kind), = e.changed
    assert kind == "inserted_synthetic" and e.text[a:b] == "(The briefs filed in this case also refer to tax, and income.)"
    for tpl in G.LEXICAL_TEMPLATES_V3 + G.CITATION_TEMPLATES_V3:
        assert not any(w in tpl.lower() for w in ("no view", "not presented", "not before", "does not reach", "not rely"))


def test_v1_functions_unchanged():
    assert G.GENERATOR_VERSION == "1.0.0"
    assert G.LEXICAL_TEMPLATES[2].startswith("(Several amicus filings discuss {terms}.")
