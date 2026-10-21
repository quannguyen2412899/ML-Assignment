"""Shared data structures. See docs/contracts.md before changing interfaces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from pandas import DataFrame
    from sklearn.pipeline import Pipeline

Config = dict[str, Any]
Branch = Literal["baseline", "chi2", "svd"]
ClassifierName = Literal["linear_svm", "multinomial_nb", "rbf_svm"]
Phase = Literal["cv", "final"]
Step = tuple[str, Any]
Fold = tuple[list[int], list[int]]


@dataclass
class PreparedData:
    frame: DataFrame
    audit: dict[str, Any]


@dataclass
class DatasetSplit:
    train: DataFrame
    test: DataFrame
    cv_folds: list[Fold]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class ExperimentSpec:
    candidate_id: str
    branch: Branch
    classifier: ClassifierName
    k: int | None
    classifier_params: dict[str, Any]


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision_spam: float
    recall_spam: float
    f1_spam: float
    confusion_matrix: list[list[int]]


@dataclass
class FinalEvaluation:
    fitted_pipeline: Pipeline
    predictions: list[int]
    metrics: ClassificationMetrics
    timings: dict[str, float]
    n_features_before: int
    n_features_after: int
