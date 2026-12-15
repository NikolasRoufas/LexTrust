"""Evaluate stored prediction files on every LexTrust track.

usage: python experiments/evaluate_predictions.py [--pred_dir results/predictions_release]
                                                  [--out results/evaluation_release.json] [--n_boot 10000]
                                                  [--dataset release|pilot]

Prediction files are grouped by model (file name ``<model>_s<seed>.parquet``); seeds of one model are averaged.
For each model the output holds: LexGLUE-SCOTUS test classification and calibration, robustness by perturbation
type with matched-control contrasts (case-level bootstrap CIs), structural probes, abstention probes and accuracy
by decision period.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.evaluation.runner import analyse_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred_dir", default=str(ROOT / "results/predictions_release"))
ap.add_argument("--out", default=str(ROOT / "results/evaluation_release.json"))
ap.add_argument("--n_boot", type=int, default=10_000)
ap.add_argument("--dataset", choices=["pilot", "release"], default="release")
a = ap.parse_args()
groups: dict[str, list[Path]] = defaultdict(list)
for f in sorted(Path(a.pred_dir).glob("*.parquet")):
    groups[re.sub(r"_s\d+$", "", f.stem)].append(f)
if not groups:
    sys.exit(f"no prediction files in {a.pred_dir}")
res = {m: analyse_predictions(fs, ROOT, a.n_boot, a.dataset) | {"n_seeds": len(fs)} for m, fs in groups.items()}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1, default=float)
print("wrote", a.out, "for", ", ".join(res))
