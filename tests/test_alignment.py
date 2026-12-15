import pandas as pd

from lextrust.preprocessing.alignment import SCDBIndex, extract_signals, norm_docket, resolve_digit_run

SCDB = pd.DataFrame([
    dict(caseId="1991-001", usCite="502 U.S. 314", sctCite="112 S. Ct. 719", ledCite="116 L. Ed. 2d 823", docket="90-925", dateDecision="1/15/1992", issueArea="1", caseName="INS v. DOHERTY"),
    dict(caseId="1998-100", usCite="527 U.S. 581", sctCite="119 S. Ct. 2176", ledCite="144 L. Ed. 2d 540", docket="98-536", dateDecision="6/22/1999", issueArea="2", caseName="OLMSTEAD v. L. C."),
    dict(caseId="2013-050", usCite="", sctCite="134 S. Ct. 3", ledCite="", docket="13-339", dateDecision="11/4/2013", issueArea="1", caseName="STANTON v. SIMS"),
    dict(caseId="1983-091", usCite="466 U.S. 668", sctCite="104 S. Ct. 2052", ledCite="80 L. Ed. 2d 674", docket="82-1554", dateDecision="5/14/1984", issueArea="1", caseName="STRICKLAND v. WASHINGTON"),
])


def test_standard_header():
    idx = SCDBIndex(SCDB)
    a = idx.align("502 U.S. 314\n112 S.Ct. 719\n116 L.Ed.2d 823\nINS v. DOHERTY.\nNo. 90-925.\nDecided Jan. 15, 1992.\n")
    assert a.case_id == "1991-001" and a.confidence == "high"
    assert {"usCite", "sctCite", "ledCite", "docket", "dateDecision"} <= set(a.signals_matched)


def test_concatenated_citations():
    idx = SCDBIndex(SCDB)
    a = idx.align("527 U.S. 581119 S.Ct. 2176144 L.Ed.2d 540\nSUPREME COURT\nNo. 98 536\n[June 22, 1999]\n")
    assert a.case_id == "1998-100"


def test_slip_opinion_uses_docket_and_date_not_body_cites():
    idx = SCDBIndex(SCDB)
    text = ("   Cite as: 571 U. S. ____ (2013)   1\n\n  Per Curiam\n\nSUPREME COURT OF THE UNITED STATES\n"
            "STANTON v. SIMS\n No. 13–339. Decided November 4, 2013\n\n PER CURIAM.\n" + "x " * 300 +
            "See Strickland v. Washington, 466 U.S. 668 (1984).")
    a = idx.align(text)
    assert a.case_id == "2013-050" and a.method == "docket+dateDecision"


def test_helpers():
    assert norm_docket("13–339") == "13-339"
    assert resolve_digit_run("527", "581119", {"527 U.S. 581"}, "{} U.S. {}") == ["527 U.S. 581"]
    s = extract_signals("502 U.S. 314\nNos. 90-954, 90-1004.\nArgued Oct. 9, 1991.\nDecided Jan. 15, 1992.")
    assert "90-954" in s.dockets and "90-1004" in s.dockets and len(s.dates) == 1
