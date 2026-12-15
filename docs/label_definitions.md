# Label definitions: SCDB issue areas (labels 0–12)

The authoritative definitions are in the SCDB online codebook (variable `issueArea`; https://scdb.la.psu.edu).
LexGLUE label = SCDB issueArea − 1. SCDB area 14, "Private Action", does not occur in LexGLUE-SCOTUS. The short
descriptions below are for orientation only; the codebook is authoritative.

| Label | SCDB issue area | Orientation |
|---|---|---|
| 0 | Criminal Procedure | rights of persons accused or convicted of crimes, search and seizure, trial procedure, sentencing, habeas corpus |
| 1 | Civil Rights | discrimination, voting, affirmative action, other non-First-Amendment civil liberties |
| 2 | First Amendment | speech, press, association, religion |
| 3 | Due Process | procedural and substantive due process not covered by criminal procedure |
| 4 | Privacy | privacy-related claims, including abortion and contraception, and freedom-of-information matters |
| 5 | Attorneys | attorneys' fees, bar admission and discipline, advertising by lawyers |
| 6 | Unions | labour unions and their relations with members and employers |
| 7 | Economic Activity | commercial and business regulation, antitrust, torts, environmental and economic matters |
| 8 | Judicial Power | jurisdiction, standing, justiciability, judicial administration, comity between courts |
| 9 | Federalism | relations between federal and state governments, preemption |
| 10 | Interstate Relations | disputes between states (e.g. boundaries, water) |
| 11 | Federal Taxation | federal tax law |
| 12 | Miscellaneous | matters that fit none of the above |

## Coding conventions

Labels are the SCDB issue areas exactly as coded by the Supreme Court Database. Some SCDB conventions differ
from what a reader of the opinion might expect. Examples (SCDB `issue` codes in parentheses):

- *Klehr v. A. O. Smith Corp.* (521 U.S. 179; civil RICO limitations period) is coded **Criminal Procedure**
  (issue 10350).
- *Markman v. Westview Instruments* (517 U.S. 370; whether a jury construes patent claims) is coded
  **Criminal Procedure** (issue 10580).
- *Romer v. Evans* (517 U.S. 620; a state constitutional amendment concerning sexual orientation, decided on equal
  protection) is coded **Privacy** (issue 50010).

These labels were checked against the SCDB 2026-01 data file: LexGLUE label = SCDB `issueArea` − 1 for each of
them. They are kept unchanged. For the wording of an issue code, consult the SCDB codebook.

A model that disagrees with such a label is not necessarily wrong about the law; the benchmark measures agreement
with the SCDB coding.
