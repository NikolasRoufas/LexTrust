"""Command-line interface: ``lextrust {download,build,validate,train,evaluate}``.

Run from a repository checkout (``pip install -e .``): the commands execute the versioned scripts in
``scripts/`` and ``experiments/`` so every reported number has one documented entry point.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _py(script: str, *args: str) -> None:
    path = ROOT / script
    if not path.exists():
        sys.exit(f"{script} not found: run the CLI from a repository checkout (pip install -e .)")
    print("+", script, *args, flush=True)
    subprocess.run([sys.executable, str(path), *args], check=True, cwd=ROOT)


def cmd_download(a) -> None:
    from lextrust.acquisition.scotus import download_scdb, load_lexglue_scotus

    p = download_scdb(ROOT / "data/raw/scdb")
    print("SCDB:", p, "(SHA-256 verified)")
    d = load_lexglue_scotus()
    print("LexGLUE-SCOTUS:", {k: len(v["text"]) for k, v in d.items()})


def cmd_build(a) -> None:
    if a.stage in ("sources", "all"):
        _py("scripts/build_sources.py")
    if a.stage in ("pilot", "all"):
        _py("scripts/build_pilot.py")
    if a.stage in ("confirm", "all"):
        _py("scripts/build_confirm.py")
    if a.stage in ("release", "all"):
        _py("scripts/build_release.py")


def cmd_validate(a) -> None:
    _py("scripts/audit_pilot.py")
    if (ROOT / "data/processed/release_test.parquet").exists():
        _py("scripts/audit_release.py")
    _py("scripts/audit_release_meta.py")
    if (ROOT / "data/processed/confirm_test.parquet").exists():
        _py("scripts/audit_confirm.py")


def cmd_train(a) -> None:
    if a.model.startswith("tfidf"):
        _py("experiments/run_sparse.py")
    else:
        _py("experiments/train_encoder.py", "--model", a.model, "--seed", str(a.seed))


def cmd_evaluate(a) -> None:
    if a.run:
        _py("experiments/predict_encoder.py", "--set", "release", "--kind", a.kind, "--name", a.model, "--run", a.run,
            "--seed", str(a.seed))
    _py("experiments/evaluate_predictions.py", "--n_boot", str(a.n_boot))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lextrust", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch SCDB (checksum-verified) and LexGLUE-SCOTUS").set_defaults(f=cmd_download)
    b = sub.add_parser("build", help="build aligned sources and the challenge sets")
    b.add_argument("--stage", choices=["sources", "pilot", "confirm", "release", "all"], default="all")
    b.set_defaults(f=cmd_build)
    sub.add_parser("validate", help="schema, leakage, perturbation, licence and annotation audits").set_defaults(f=cmd_validate)
    t = sub.add_parser("train", help="train a baseline (tfidf | bert | roberta | deberta | modernbert)")
    t.add_argument("--model", required=True)
    t.add_argument("--seed", type=int, default=13)
    t.set_defaults(f=cmd_train)
    e = sub.add_parser("evaluate", help="predict with a checkpoint (optional), then evaluate all stored predictions")
    e.add_argument("--model")
    e.add_argument("--run", help="checkpoint directory")
    e.add_argument("--kind", choices=["encoder", "legalsenn", "hier"], default="encoder")
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--n_boot", type=int, default=10_000)
    e.set_defaults(f=cmd_evaluate)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
