"""Owner: member 3. Shared metrics and timed final holdout evaluation."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from .contracts import ClassificationMetrics, DatasetSplit, FinalEvaluation

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> ClassificationMetrics:
    """Use spam=1, zero_division=0 and confusion matrix labels=[0, 1]."""
    raise NotImplementedError("Member 3: implement compute_metrics")


def evaluate_final(
    pipeline: Pipeline, split: DatasetSplit, *, prediction_repeats: int = 5
) -> FinalEvaluation:
    """Fit an unfitted pipeline on all train; evaluate test using common timing.

    No hyperparameter selection here. Timings follow docs/contracts.md.
    """
    raise NotImplementedError("Member 3: implement evaluate_final")
