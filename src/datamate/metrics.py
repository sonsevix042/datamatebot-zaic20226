"""Backward-compatible shim: use `datamate.benchmark.metrics`."""

from .benchmark.metrics import (  # noqa: F401
    VALID_TYPES,
    canonicalize_for_voting,
    evaluate_predictions,
    score_single,
    validate_prediction_record,
)
