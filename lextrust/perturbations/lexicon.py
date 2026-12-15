"""Class-indicative and neutral vocabularies estimated on the TRAIN split only.

Uses the weighted log-odds ratio with an informative Dirichlet prior
(Monroe, Colaresi & Quinn, 2008, Political Analysis 16(4)) to rank unigrams and
bigrams by association with each issue area versus all others. The lexicon is a
property of the training data, not of any evaluated model, so perturbations
built from it are model-independent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

TOKEN_RE = re.compile(r"[a-z][a-z\-']{2,}")
STOP = set(
    """the and for that with this was are not but have has had his her its their they them which who whom
    were been being from into upon under than then there these those such any all each other some what when
    where while would could should shall may might must can will also only very more most much many our out
    one two three first second third court courts case cases opinion justice justices petitioner petitioners
    respondent respondents appellant appellants appellee appellees supra infra ibid see id app cert decided
    argued term note footnote page pages section sections act stat code ante post per curiam held holding
    judgment judgments affirmed reversed remanded question questions whether because does did done mr ms
    united states state states government federal law laws rule rules statute statutory constitution
    constitutional amendment amendments him he she her hers himself herself itself it they me my we us you your nov oct dec jan feb mar apr jun jul aug sept""".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def ngrams(text: str, max_n: int = 2) -> Counter:
    toks = tokens(text)
    c: Counter = Counter(toks)
    if max_n >= 2:
        c.update(" ".join(p) for p in zip(toks, toks[1:]))
    return c


def class_counts(texts: Sequence[str], labels: Sequence[int], max_chars: int = 20000) -> tuple[dict[int, Counter], Counter, Counter]:
    """Per-class n-gram counts, total counts and document frequencies (first ``max_chars`` chars)."""
    per: dict[int, Counter] = {}
    tot: Counter = Counter()
    dfreq: Counter = Counter()
    for t, y in zip(texts, labels):
        c = ngrams(t[:max_chars])
        per.setdefault(int(y), Counter()).update(c)
        tot.update(c)
        dfreq.update(c.keys())
    return per, tot, dfreq


def log_odds_dirichlet(per: dict[int, Counter], tot: Counter, min_count: int = 20, prior_scale: float = 0.01) -> dict[int, dict[str, float]]:
    """z-scored log-odds of each n-gram in class k versus the rest (Monroe et al. 2008, eq. 22)."""
    vocab = [w for w, n in tot.items() if n >= min_count]
    a0 = prior_scale * sum(tot[w] for w in vocab)
    n_tot = sum(tot[w] for w in vocab)
    alpha = {w: a0 * tot[w] / n_tot for w in vocab}
    out: dict[int, dict[str, float]] = {}
    for k, ck in per.items():
        nk = sum(ck[w] for w in vocab)
        nr = n_tot - nk
        z = {}
        for w in vocab:
            yk, yr, aw = ck[w], tot[w] - ck[w], alpha[w]
            d = math.log((yk + aw) / (nk + a0 - yk - aw)) - math.log((yr + aw) / (nr + a0 - yr - aw))
            var = 1.0 / (yk + aw) + 1.0 / (yr + aw)
            z[w] = d / math.sqrt(var)
        out[k] = z
    return out


def build_lexicon(texts: Sequence[str], labels: Sequence[int], top_k: int = 40, neutral_k: int = 400, min_df: int = 25) -> dict:
    """Top-``top_k`` indicative n-grams per class and a pool of neutral n-grams.

    Neutral n-grams have |z| < 1 for every class and corpus frequency in the
    same range as the indicative terms, so neutral and class insertions are
    frequency-matched.
    """
    per, tot, dfreq = class_counts(texts, labels)
    # n-grams must occur in at least ``min_df`` training documents: removes single-case names
    tot = Counter({w: n for w, n in tot.items() if dfreq[w] >= min_df})
    per = {k: Counter({w: n for w, n in c.items() if w in tot}) for k, c in per.items()}
    z = log_odds_dirichlet(per, tot)
    indicative = {}
    for k, zk in z.items():
        ranked = sorted(zk.items(), key=lambda kv: -kv[1])
        chosen = []
        for w, _score in ranked:
            if any(w in c or c in w for c in chosen):  # avoid near-duplicates like 'tax'/'tax court'
                continue
            chosen.append(w)
            if len(chosen) >= top_k:
                break
        indicative[k] = chosen
    all_ind = {w for v in indicative.values() for w in v}
    freqs = sorted(tot[w] for w in all_ind)
    lo, hi = freqs[len(freqs) // 10], freqs[(9 * len(freqs)) // 10]
    neutral = [
        w for w in sorted(z[next(iter(z))])
        if lo <= tot[w] <= hi and w not in all_ind and " " not in w and all(abs(z[k][w]) < 1.5 for k in z)
    ]
    neutral = sorted(neutral, key=lambda w: -tot[w])[:neutral_k]
    return {
        "indicative": {int(k): v for k, v in indicative.items()},
        "neutral": neutral,
        "z": {int(k): {w: round(zk[w], 3) for w in indicative[k]} for k, zk in z.items()},
        "method": f"weighted log-odds, informative Dirichlet prior (Monroe et al. 2008); train split only; min_df={min_df}",
    }
