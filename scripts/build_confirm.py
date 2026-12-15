"""Build the v0.2 confirmatory challenge set: python scripts/build_confirm.py [configs/confirm.yaml]"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.datasets.build_confirm import build  # noqa: E402

cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/confirm.yaml"
man = build(ROOT, cfg)
print(json.dumps({k: v for k, v in man.items() if k not in ("cases", "config")}, indent=1))
