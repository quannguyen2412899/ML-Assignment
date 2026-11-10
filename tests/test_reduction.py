"""Behavioural tests for sms_spam.reduction (no dependency on other modules)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer

from sms_spam.reduction import (
    BoundedSelectKBest,
    BoundedTruncatedSVD,
    InvalidComponentCountError,
    build_reduction,
)

CONFIG = {
    "chi2": {"score_func": "chi2"},
    "svd": {"algorithm": "randomized", "n_iter": 5},
    "normalizer": {"norm": "l2", "copy": True},
}


def _tfidf(n_samples: int = 40, n_features: int = 30) -> tuple[sparse.csr_matrix, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * (n_samples // 2))
    dense = rng.poisson(0.3, size=(n_samples, n_features))
    dense[y == 1, :3] += 2  # make a few columns informative
    return TfidfTransformer().fit_transform(sparse.csr_matrix(dense)), y


def test_baseline_is_passthrough_and_rejects_k() -> None:
    assert build_reduction("baseline", None, 42, config=CONFIG) == [
        ("reduce", "passthrough"), ("normalize", "passthrough"),
    ]
    with pytest.raises(ValueError):
        build_reduction("baseline", 10, 42, config=CONFIG)


def test_builders_return_fresh_unfitted_objects() -> None:
    first = build_reduction("svd", 5, 42, config=CONFIG)
    second = build_reduction("svd", 5, 42, config=CONFIG)
    assert first[0][1] is not second[0][1]
    assert not hasattr(first[0][1], "components_")


def test_chi2_keeps_exactly_k_non_negative_columns() -> None:
    x, y = _tfidf()
    (_, selector), (_, norm) = build_reduction("chi2", 7, 42, config=CONFIG)
    out = selector.fit_transform(x, y)
    assert out.shape == (40, 7) and out.min() >= 0 and norm == "passthrough"


def test_svd_outputs_k_unit_rows() -> None:
    x, _ = _tfidf()
    (_, svd), (_, norm) = build_reduction("svd", 5, 42, config=CONFIG)
    out = norm.fit_transform(svd.fit_transform(x))
    assert out.shape == (40, 5)
    assert np.allclose(np.linalg.norm(out, axis=1)[np.linalg.norm(out, axis=1) > 0], 1.0)


def test_svd_is_reproducible_for_a_seed() -> None:
    x, _ = _tfidf()
    a = build_reduction("svd", 5, 42, config=CONFIG)[0][1].fit_transform(x)
    b = build_reduction("svd", 5, 42, config=CONFIG)[0][1].fit_transform(x)
    assert np.allclose(a, b)


@pytest.mark.parametrize("k", [31, 1000])
def test_chi2_k_above_features_is_invalid_component_count(k: int) -> None:
    x, y = _tfidf()
    with pytest.raises(InvalidComponentCountError):
        BoundedSelectKBest(k=k).fit(x, y)


@pytest.mark.parametrize("k", [30, 40, 0])
def test_svd_k_must_be_below_min_dimension(k: int) -> None:
    x, _ = _tfidf()
    with pytest.raises(InvalidComponentCountError):
        BoundedTruncatedSVD(n_components=k).fit(x)


@pytest.mark.parametrize(
    "branch,k,seed",
    [("pca", 5, 42), ("svd", None, 42), ("svd", 0, 42), ("svd", True, 42), ("svd", 5, -1)],
)
def test_builder_rejects_invalid_arguments(branch: str, k: object, seed: int) -> None:
    with pytest.raises(ValueError):
        build_reduction(branch, k, seed, config=CONFIG)  # type: ignore[arg-type]


def test_config_missing_or_unsupported_keys_are_errors() -> None:
    broken = {**CONFIG, "svd": {"algorithm": "randomized"}}
    with pytest.raises(ValueError):
        build_reduction("svd", 5, 42, config=broken)
    with pytest.raises(ValueError):
        build_reduction("svd", 5, 42, config={**CONFIG, "svd": {"algorithm": "arpack", "n_iter": 5}})
