"""Phụ trách: Thành viên 3. Ghép các hàm khởi tạo chung; không huấn luyện hay truy cập tệp."""
from __future__ import annotations

from typing import TYPE_CHECKING
from numbers import Integral
from sklearn.pipeline import Pipeline
from .contracts import Config, ExperimentSpec
from .classifiers import build_classifier
from .preprocessing import build_preprocessor
from .representation import build_representation
from .reduction import build_reduction

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def build_pipeline(spec: ExperimentSpec, config: Config) -> Pipeline:
    """Trả về sáu bước mới: preprocess/counts/tfidf/reduce/normalize/classifier.

    Chuyển config["preprocessing"] cho build_preprocessor,
    config["representation"] cho build_representation và
    config["reduction"] cho build_reduction(..., config=...).
    Lấy seed chung từ config["protocol"]["seed"].
    Từ chối svd + multinomial_nb và tổ hợp nhánh/k không hợp lệ.
    """
    if spec.branch not in ("baseline", "chi2", "svd"):
        raise ValueError(f"Nhánh không được hỗ trợ: {spec.branch!r}")
    if spec.branch == "baseline":
        if spec.k is not None:
            raise ValueError("Nhánh baseline yêu cầu k=None")
    elif isinstance(spec.k, bool) or not isinstance(spec.k, Integral) or spec.k <= 0:
        raise ValueError(f"Nhánh {spec.branch} yêu cầu k là số nguyên dương")
    if spec.branch == "svd" and spec.classifier == "multinomial_nb":
        raise ValueError("SVD có thể tạo đặc trưng âm nên không tương thích với MultinomialNB")
    try:
        seed = config["protocol"]["seed"]
        preprocessing = config["preprocessing"]
        representation = config["representation"]
        reduction = config["reduction"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Thiếu cấu hình bắt buộc cho pipeline: {exc}") from exc
    classifier = build_classifier(spec.classifier, spec.classifier_params, seed)
    representation_steps = build_representation(representation)
    reduction_steps = build_reduction(spec.branch, spec.k, seed, config=reduction)
    if [name for name, _ in representation_steps] != ["counts", "tfidf"]:
        raise ValueError("Hàm khởi tạo biểu diễn phải trả về hai bước counts/tfidf")
    if [name for name, _ in reduction_steps] != ["reduce", "normalize"]:
        raise ValueError("Hàm khởi tạo giảm chiều phải trả về hai bước reduce/normalize")
    return Pipeline([
        ("preprocess", build_preprocessor(preprocessing)),
        *representation_steps,
        *reduction_steps,
        ("classifier", classifier),
    ])
