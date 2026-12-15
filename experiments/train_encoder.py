"""Train one encoder baseline (one seed) with the LegalSENN recipe.

usage: python experiments/train_encoder.py --model roberta --seed 13 [--max_length 512]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.models.encoders import train_encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--max_length", type=int, default=512)
ap.add_argument("--runs", default=os.environ.get("LEXTRUST_RUNS", str(ROOT / "runs")))
a = ap.parse_args()
reg = yaml.safe_load(open(ROOT / "configs/models.yaml"))["encoders"][a.model]
df = pd.read_parquet(ROOT / "data/processed/scotus_documents.parquet", columns=["lexglue_split", "text", "label"])
tr, va = df[df.lexglue_split == "train"], df[df.lexglue_split == "validation"]
rd = Path(a.runs) / f"{a.model}_L{a.max_length}_s{a.seed}"
s = train_encoder(reg["hf"], tr.text.tolist(), tr.label.tolist(), va.text.tolist(), va.label.tolist(), rd, a.seed,
                  max_length=a.max_length, revision=reg["revision"])
print(json.dumps(s))
