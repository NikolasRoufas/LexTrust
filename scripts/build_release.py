import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lextrust.datasets.build_release import build  # noqa: E402

man = build(ROOT, ROOT / "configs/release.yaml")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cases"} for k, v in man["splits"].items()}, indent=1))
