"""Phụ trách: Thành viên 3. Tính chỉ số chung và đo thời gian đánh giá cuối trên tập kiểm tra."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from numbers import Integral
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from .contracts import ClassificationMetrics, DatasetSplit, FinalEvaluation

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> ClassificationMetrics:
    """Dùng spam=1, zero_division=0 và ma trận nhầm lẫn với labels=[0, 1]."""
    true = _binary_labels(y_true, "y_true")
    pred = _binary_labels(y_pred, "y_pred")
    if len(true) != len(pred):
        raise ValueError("y_true và y_pred phải có cùng số phần tử")
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, pred, average="binary", pos_label=1, zero_division=0
    )
    return ClassificationMetrics(
        accuracy=float(accuracy_score(true, pred)),
        precision_spam=float(precision), recall_spam=float(recall), f1_spam=float(f1),
        confusion_matrix=confusion_matrix(true, pred, labels=[0, 1]).tolist(),
    )


def _binary_labels(values: Sequence[int], name: str) -> np.ndarray:
    labels = np.asarray(values)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} phải là dãy một chiều, không rỗng")
    if labels.dtype.kind not in "biu" or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{name} chỉ được chứa nhãn số nguyên 0 và 1")
    return labels


def _timed_median(operation, repeats: int) -> float:
    operation()  # Chạy khởi động một lần cho mỗi thao tác cần đo.
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        durations.append(perf_counter() - start)
    return float(median(durations))


def evaluate_final(
    pipeline: Pipeline, split: DatasetSplit, *, prediction_repeats: int = 5
) -> FinalEvaluation:
    """Huấn luyện pipeline mới trên toàn bộ tập huấn luyện và đánh giá tập kiểm tra.

    Không chọn siêu tham số tại đây. Đo thời gian theo docs/contracts.md.
    """
    if (isinstance(prediction_repeats, bool)
            or not isinstance(prediction_repeats, Integral) or prediction_repeats < 1):
        raise ValueError("prediction_repeats phải là số nguyên dương")
    expected = ["preprocess", "counts", "tfidf", "reduce", "normalize", "classifier"]
    if [name for name, _ in pipeline.steps] != expected:
        raise ValueError(f"Các bước pipeline bắt buộc: {expected}")
    for name, frame in (("train", split.train), ("test", split.test)):
        if not {"sample_id", "text", "label"}.issubset(frame.columns):
            raise ValueError(f"Tập {name} phải có các cột sample_id, text và label")
        labels = _binary_labels(frame["label"], f"{name}.label")
        if set(labels.tolist()) != {0, 1}:
            raise ValueError(f"Tập {name} phải có cả hai lớp ham và spam")
        if not frame["sample_id"].is_unique:
            raise ValueError(f"sample_id trong tập {name} phải duy nhất")
        if not frame["text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all():
            raise ValueError(f"Cột text của tập {name} phải chứa các chuỗi không rỗng")
    if set(split.train["sample_id"]) & set(split.test["sample_id"]):
        raise ValueError("sample_id của tập huấn luyện và tập kiểm tra không được giao nhau")

    # Sao chép cấu hình để huấn luyện mới, kể cả khi đầu vào là mô hình đã huấn luyện.
    fitted = clone(pipeline)
    train_text = split.train["text"].tolist()
    test_text = split.test["text"].tolist()
    start = perf_counter()
    fitted.fit(train_text, split.train["label"].to_numpy())
    fit_seconds = perf_counter() - start

    features = fitted[:-1]
    classifier = fitted.named_steps["classifier"]
    test_features = features.transform(test_text)
    predictions = fitted.predict(test_text)
    metrics = compute_metrics(split.test["label"], predictions)
    timings = {
        "pipeline_fit_seconds": float(fit_seconds),
        "feature_transform_seconds": _timed_median(
            lambda: features.transform(test_text), prediction_repeats),
        "classifier_predict_seconds": _timed_median(
            lambda: classifier.predict(test_features), prediction_repeats),
        "pipeline_predict_seconds": _timed_median(
            lambda: fitted.predict(test_text), prediction_repeats),
    }
    timings["total_fit_predict_seconds"] = (
        timings["pipeline_fit_seconds"] + timings["pipeline_predict_seconds"]
    )
    before = len(fitted.named_steps["counts"].vocabulary_)
    reducer = fitted.named_steps["reduce"]
    if isinstance(reducer, str) and reducer == "passthrough":
        after = before
    elif hasattr(reducer, "components_"):
        after = reducer.components_.shape[0]
    else:
        after = int(reducer.get_support().sum())
    return FinalEvaluation(
        fitted_pipeline=fitted, predictions=[int(value) for value in predictions],
        metrics=metrics, timings=timings,
        n_features_before=int(before), n_features_after=int(after),
    )
