"""Phụ trách: Thành viên 3. Khởi tạo bộ phân loại chưa huấn luyện."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
from copy import deepcopy

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, SVC
from .contracts import ClassifierName

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def build_classifier(name: ClassifierName, params: dict[str, Any], seed: int) -> BaseEstimator:
    """Trả về bộ phân loại mới, chưa huấn luyện, theo giao diện chung.

    params gồm fixed_params và một tổ hợp từ grid; bộ điều phối chịu
    trách nhiệm từ chối khóa trùng trước khi gộp. LinearSVC/SVC nhận
    random_state=seed; không nhận random_state trong params và không
    truyền tham số này cho MultinomialNB. Giữ nguyên các thiết lập
    tường minh trong main.json, không thay bằng mặc định cục bộ.
    """
    factories = {"linear_svm": LinearSVC, "multinomial_nb": MultinomialNB, "rbf_svm": SVC}
    if name not in factories:
        raise ValueError(f"Tên bộ phân loại không được hỗ trợ: {name!r}")
    if not isinstance(params, dict):
        raise ValueError("Tham số bộ phân loại phải là từ điển")
    if "random_state" in params:
        raise ValueError("random_state chỉ được lấy từ protocol.seed")
    # Bộ điều phối phát hiện khóa trùng giữa fixed_params và grid trước khi gộp.
    options = deepcopy(params)
    if name != "multinomial_nb":
        options["random_state"] = seed
    if name == "rbf_svm":
        if options.get("kernel", "rbf") != "rbf":
            raise ValueError("rbf_svm yêu cầu kernel='rbf'")
        options["kernel"] = "rbf"
    try:
        return factories[name](**options)
    except TypeError as exc:
        raise ValueError(f"Tham số không hợp lệ cho {name}: {exc}") from exc
