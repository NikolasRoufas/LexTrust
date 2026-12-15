"""Predict every evaluation item with one trained checkpoint and store probabilities.

usage:
  python experiments/predict_encoder.py --kind encoder   --name roberta     --run runs/roberta_L512_s13 --seed 13
  python experiments/predict_encoder.py --kind legalsenn --name legalsenn   --run $LEGALSENN_RUNS/senn_K16_L512_s13 --seed 13
  python experiments/predict_encoder.py --kind hier      --name hier_legalbert --run $LEGALSENN_RUNS/hier_L8192_s13 --seed 13
  add --set release to score the 0.1.0 release sets (results/predictions_release/)
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.evaluation.predictions import confirm_items, evaluation_items, release_items, run_predictions  # noqa: E402
from lextrust.models.encoders import HierarchicalModel, load_encoder_run, load_legalsenn_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["encoder", "legalsenn", "hier"], required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--set", choices=["pilot", "confirm", "release"], default="release",
                help="pilot = frozen pilot sets; confirm = held-out set; release = 0.1.0 release sets")
a = ap.parse_args()
OUT_DIRS = {"pilot": "results/predictions", "confirm": "results/predictions_confirm", "release": "results/predictions_release"}
out = ROOT / OUT_DIRS[a.set] / f"{a.name}_s{a.seed}.parquet"
if out.exists():
    print("exists", out)
    sys.exit(0)
code = Path(os.path.expandvars(yaml.safe_load(open(ROOT / "configs/models.yaml"))["legalsenn_study"]["code"]))
run = Path(a.run)
if a.kind == "encoder":
    m = load_encoder_run(run, a.name)
elif a.kind == "legalsenn":
    m = load_legalsenn_run(run, code, a.name)
else:
    m = HierarchicalModel(run, code, a.name)
items = {"pilot": evaluation_items, "confirm": confirm_items, "release": release_items}[a.set](ROOT)
run_predictions(m.predict_proba, items, out, {"model": a.name, "seed": a.seed, "family": m.family,
                                              "input_budget": f"head{m.max_input_tokens}", "confidence_source": "softmax",
                                              "checkpoint": run.name})   # run directory name only, no host paths
print("done", out)
