"""Tests for the v0.2 generators (confirmatory set)."""

import random

from lextrust.perturbations import generators as G
from lextrust.preprocessing.segment import segment_document

SYL = ("Respondent sued under the Act. The District Court dismissed, holding the claim barred. The Court of Appeals "
       "reversed. Held: The claim is not barred because the statute of limitations was tolled. Pp. 3-9. ") * 3
MAJ = ("The question in this case is whether the limitations period was tolled. We hold that it was. " * 60)
DOC = ("502 U.S. 314\nX v. Y.\nNo. 1.\nDecided Jan. 15, 1992.\n\nSyllabus\n" + SYL + "\n"
       "Justice SCALIA delivered the opinion of the Court.\n" + MAJ + "\nJustice STEVENS, dissenting.\nI disagree.\n")


def test_case_names_v2():
    assert G.short_case_name_v2("BOARD OF TRUSTEES OF STATE UNIV. OF N.Y. v. FOX") == "Board of Trustees v. Fox"
    assert G.short_case_name_v2("MCCULLOCH v. MARYLAND") == "McCulloch v. Maryland"
    assert G.short_case_name_v2("NAACP v. BUTTON") == "NAACP v. Button"
    assert G.short_case_name_v2("CITY OF RIVERSIDE v. RIVERA") == "City of Riverside v. Rivera"
    assert G.short_case_name_v2("LEDBETTER v. THE GOODYEAR TIRE & RUBBER COMPANY, INC.") == "Ledbetter v. Goodyear Tire & Rubber"
    assert G.short_case_name_v2("O'BRIEN v. SKINNER") == "O'Brien v. Skinner"
    # v1 is unchanged (frozen pilot must rebuild byte-identically)
    assert G.short_case_name("BOARD OF TRUSTEES OF STATE UNIV. v. FOX") == "Board Of Trustees Of v. Fox"


def test_balanced_sampler_spreads_reuse():
    s = G.BalancedSampler(random.Random(0))
    pool = [f"c{i}" for i in range(10)]
    for _ in range(25):
        s.pick(pool, 2)          # 50 draws over 10 items
    assert s.max_reuse() == 5 and min(s.uses.values()) == 5


def test_tail_control_v2_exact_length():
    for n in (500, 1234, 3000):
        e = G.tail_removal_control_v2(DOC, n)
        assert e is not None and abs(e.meta["removed_chars"] - n) <= 0.02 * n and DOC.startswith(e.text)


def test_syllabus_swaps_keep_position_and_length():
    seg = segment_document(DOC)
    s = seg.first("syllabus")
    n = s.end - s.start
    donor = ("The petitioner challenged a tax assessment. The Tax Court upheld it. Held: The assessment was valid. " * 20)
    e = G.syllabus_swap(DOC, seg, donor)
    assert e is not None
    (a, b, role), = e.changed
    assert role == "replaced" and a == s.start and abs((b - a) - n) <= 0.05 * n
    assert e.text[:a] == DOC[: s.start] and e.text[b:] == DOC[s.end:]
    assert e.text[a:b] in donor
    own = G.syllabus_to_own_majority(DOC, seg)
    assert own is not None
    (a2, b2, _), = own.changed
    assert a2 == s.start and own.text[a2:b2] in DOC[seg.first("majority").start:]


def test_majority_span_swap_matches_length():
    seg = segment_document(DOC)
    donor = "Interstate commerce was burdened by the state tax on the carrier. " * 80
    e = G.majority_span_swap(DOC, seg, donor, 400)
    assert e is not None
    (a, b, _), = e.changed
    assert abs((b - a) - 400) <= 20 and e.text[a:b] in donor
