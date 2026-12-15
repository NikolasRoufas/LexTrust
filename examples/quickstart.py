"""Load LexTrust from the Hugging Face Hub and inspect one case with its matched items.

usage: python examples/quickstart.py
"""

import json

from datasets import load_dataset

rob = load_dataset("kanekiii/lextrust", "scotus_robustness", split="test")
print(rob)

case_id = rob[0]["pair_id"]
case = rob.filter(lambda x: x["pair_id"] == case_id)
print(f"\ncase {case_id}: {len(case)} items")
for item in case:
    print(f"  {item['perturbation_type']:26s} control={item['is_control']!s:5s} status={item['validation_status']}")

# the text inserted by a cross-class lexical perturbation, located by its character offsets
item = case.filter(lambda x: x["perturbation_type"] == "lexical_cross_class")[0]
for span in json.loads(item["changed_spans"]):
    print("\ninserted:", item["modified_text"][span["start"]:span["end"]])
