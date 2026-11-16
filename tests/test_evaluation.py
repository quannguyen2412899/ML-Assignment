"""Behavioural tests for sms_spam.evaluation (owner: member 3)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from sms_spam.contracts import DatasetSplit, ExperimentSpec
from sms_spam.evaluation import compute_metrics, evaluate_final
from sms_spam.pipelines import build_pipeline

from test_pipelines import CONFIG, _corpus

TIMING_KEYS = {"pipeline_fit_seconds", "feature_transform_seconds", "classifier_predict_seconds",
               "pipeline_predict_seconds", "total_fit_predict_seconds"}


# ------------------------------------------------------------- compute_metrics

def test_metrics_match_hand_computed_values() -> None:
    #            TN TN FP | FN TP TP TP
    y_true = [0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 1, 1, 1]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics.accuracy == pytest.approx(5 / 7)
    assert metrics.precision_spam == pytest.approx(3 / 4)
    assert metrics.recall_spam == pytest.approx(3 / 4)
    assert metrics.f1_spam == pytest.approx(3 / 4)


def test_confusion_matrix_is_tn_fp_fn_tp() -> None:
    metrics = compute_metrics([0, 0, 0, 1, 1], [0, 1, 1, 0, 1])
    assert metrics.confusion_matrix == [[1, 2], [1, 1]]


def test_confusion_matrix_keeps_both_labels_when_one_class_missing() -> None:
    metrics = compute_metrics([0, 0, 0], [0, 0, 0])
    assert metrics.confusion_matrix == [[3, 0], [0, 0]]


def test_zero_division_gives_zero_instead_of_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # UndefinedMetricWarning would fail the test
        metrics = compute_metrics([0, 1, 1], [0, 0, 0])
    assert metrics.precision_spam == 0.0
    assert metrics.recall_spam == 0.0
    assert metrics.f1_spam == 0.0


def test_metrics_are_plain_python_types() -> None:
    metrics = compute_metrics(np.array([0, 1]), np.array([0, 1]))
    assert all(type(value) is float for value in
               (metrics.accuracy, metrics.precision_spam, metrics.recall_spam, metrics.f1_spam))
    assert all(type(value) is int for row in metrics.confusion_matrix for value in row)


@pytest.mark.parametrize(
    "y_true,y_pred",
    [([0, 1], [0]), ([], []), ([0, 2], [0, 1]), (["ham", "spam"], [0, 1]),
     ([0.0, 1.0], [0, 1]), ([[0, 1]], [[0, 1]])],
)
def test_metrics_reject_invalid_labels(y_true: Any, y_pred: Any) -> None:
    with pytest.raises(ValueError):
        compute_metrics(y_true, y_pred)


# --------------------------------------------------------------- evaluate_final

def _split(n_train: int = 40, n_test: int = 12) -> DatasetSplit:
    texts, labels = _corpus(n_train + n_test)
    frame = pd.DataFrame({"sample_id": [f"s{i}" for i in range(len(texts))],
                          "text": texts, "label": labels})
    return DatasetSplit(train=frame.iloc[:n_train].reset_index(drop=True),
                        test=frame.iloc[n_train:].reset_index(drop=True),
                        cv_folds=[], manifest={})


def _pipeline(branch: str = "baseline", k: int | None = None) -> Pipeline:
    spec = ExperimentSpec(candidate_id="t", branch=branch, classifier="linear_svm",  # type: ignore[arg-type]
                          k=k, classifier_params={"C": 1.0, "dual": "auto", "max_iter": 10000})
    return build_pipeline(spec, CONFIG)


@pytest.mark.parametrize("branch,k", [("baseline", None), ("chi2", 6), ("svd", 6)])
def test_evaluate_final_reports_metrics_dimensions_and_predictions(branch: str, k: int | None) -> None:
    split = _split()
    result = evaluate_final(_pipeline(branch, k), split, prediction_repeats=2)
    assert len(result.predictions) == len(split.test)
    assert all(type(value) is int for value in result.predictions)
    assert result.metrics == compute_metrics(split.test["label"], result.predictions)
    vocabulary = len(result.fitted_pipeline.named_steps["counts"].vocabulary_)
    assert result.n_features_before == vocabulary
    assert result.n_features_after == (vocabulary if k is None else k)


def test_evaluate_final_fits_a_clone_and_leaves_input_unfitted() -> None:
    pipeline = _pipeline()
    result = evaluate_final(pipeline, _split(), prediction_repeats=1)
    assert result.fitted_pipeline is not pipeline
    assert not hasattr(pipeline.named_steps["counts"], "vocabulary_")
    assert hasattr(result.fitted_pipeline.named_steps["counts"], "vocabulary_")


def test_evaluate_final_vocabulary_comes_from_train_only() -> None:
    split = _split()
    split.test.loc[0, "text"] = "zzzonlyintest free win"
    result = evaluate_final(_pipeline(), split, prediction_repeats=1)
    assert "zzzonlyintest" not in result.fitted_pipeline.named_steps["counts"].vocabulary_


def test_evaluate_final_timings_are_complete_and_consistent() -> None:
    result = evaluate_final(_pipeline("svd", 6), _split(), prediction_repeats=2)
    assert set(result.timings) == TIMING_KEYS
    assert all(value >= 0 for value in result.timings.values())
    assert result.timings["total_fit_predict_seconds"] == pytest.approx(
        result.timings["pipeline_fit_seconds"] + result.timings["pipeline_predict_seconds"]
    )


@pytest.mark.parametrize("repeats", [0, -1, True, 1.5, "3"])
def test_evaluate_final_rejects_bad_repeats(repeats: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_final(_pipeline(), _split(), prediction_repeats=repeats)


def test_evaluate_final_rejects_pipeline_without_contract_steps() -> None:
    pipeline = _pipeline()
    broken = Pipeline(pipeline.steps[:3] + pipeline.steps[5:])
    with pytest.raises(ValueError):
        evaluate_final(broken, _split(), prediction_repeats=1)


def _mutate_overlap(split: DatasetSplit) -> None:
    split.test.loc[0, "sample_id"] = split.train.loc[0, "sample_id"]


def _mutate_single_class(split: DatasetSplit) -> None:
    split.test["label"] = 0


def _mutate_empty_text(split: DatasetSplit) -> None:
    split.train.loc[3, "text"] = "   "


def _mutate_duplicate_id(split: DatasetSplit) -> None:
    split.train.loc[1, "sample_id"] = split.train.loc[0, "sample_id"]


def _mutate_missing_column(split: DatasetSplit) -> None:
    split.test = split.test.drop(columns="sample_id")


@pytest.mark.parametrize(
    "mutate", [_mutate_overlap, _mutate_single_class, _mutate_empty_text,
               _mutate_duplicate_id, _mutate_missing_column],
)
def test_evaluate_final_rejects_invalid_splits(mutate: Any) -> None:
    split = _split()
    mutate(split)
    with pytest.raises(ValueError):
        evaluate_final(_pipeline(), split, prediction_repeats=1)
