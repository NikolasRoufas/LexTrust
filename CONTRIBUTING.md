# Contributing to LexTrust

Thank you for your interest in LexTrust. Contributions that improve the correctness, documentation or
reproducibility of the benchmark are welcome.

## Reporting issues

Please open an issue for:

- **data problems**: an item whose edit changes the legal issue, a wrong label, a broken offset or a source
  document problem. Include the item `id` and explain the problem;
- **bugs** in the code, with the command, the full error message and your Python and package versions;
- **documentation** that is unclear or inaccurate.

Data reports are especially valuable while human validation of the challenge items is pending.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Install the development dependencies: `pip install -e ".[dev]"`.
3. Keep changes focused. New functionality needs tests in `tests/`.
4. Run `pytest -q` and `ruff check lextrust tests scripts experiments examples` before opening the pull request.
5. Describe what changed and why.

Changes that alter the released data (generators, sampling, configurations in `configs/`) change the benchmark.
They need a new version number, updated checksums in `configs/release_checksums.json` and an entry in
`CHANGELOG.md`. Please open an issue to discuss such changes first.

## Submitting results

LexTrust does not yet host a results table. If you report results, state each model's input budget, the number
of training seeds and the confidence intervals of the matched contrasts (see `docs/evaluation.md`).
