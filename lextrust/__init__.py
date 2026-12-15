"""LexTrust: a diagnostic benchmark for robustness, faithfulness and explainability in legal language understanding."""

from lextrust.constants import BENCHMARK_VERSION as __version__  # noqa: F401


def load_benchmark(*args, **kwargs):
    """See :func:`lextrust.datasets.loader.load_benchmark`."""
    from lextrust.datasets.loader import load_benchmark as _lb

    return _lb(*args, **kwargs)


def evaluate(*args, **kwargs):
    """See :func:`lextrust.evaluation.runner.evaluate`."""
    from lextrust.evaluation.runner import evaluate as _ev

    return _ev(*args, **kwargs)
