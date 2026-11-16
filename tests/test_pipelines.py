"""Behavioural tests for sms_spam.classifiers and sms_spam.pipelines (owner: member 3)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from sms_spam.classifiers import build_classifier
from sms_spam.contracts import ExperimentSpec
from sms_spam.pipelines import build_pipeline

STEP_NAMES = ["preprocess", "counts", "tfidf", "reduce", "normalize", "classifier"]

CONFIG: dict[str, Any] = {
    "protocol": {"seed": 42},
    "preprocessing": {"unicode_normalization": "NFC", "lowercase": True,
                      "collapse_whitespace": True, "strip": True},
    "representation": {
        "count": {"analyzer": "word", "ngram_range": [1, 1], "lowercase": False, "strip_accents": None,
                  "stop_words": None, "token_pattern": r"(?u)\b\w\w+\b", "min_df": 1, "max_df": 1.0,
                  "max_features": None, "binary": False},
        "tfidf": {"use_idf": True, "smooth_idf": True, "sublinear_tf": False, "norm": "l2"},
    },
    "reduction": {"chi2": {"score_func": "chi2"}, "svd": {"algorithm": "randomized", "n_iter": 5},
                  "normalizer": {"norm": "l2", "copy": True}},
}
SVM_PARAMS = {"C": 1.0, "dual": "auto", "max_iter": 10000}


def _spec(branch: str, k: int | None, classifier: str = "linear_svm",
          params: dict[str, Any] | None = None) -> ExperimentSpec:
    return ExperimentSpec(candidate_id=f"{branch}_{classifier}_{k}", branch=branch,  # type: ignore[arg-type]
                          classifier=classifier, k=k,  # type: ignore[arg-type]
                          classifier_params=dict(SVM_PARAMS if params is None else params))


def _corpus(n: int = 40) -> tuple[list[str], np.ndarray]:
    """Small separable corpus: spam uses promo words, ham uses chat words."""
    spam_words = ["free", "win", "prize", "cash", "call", "claim", "urgent", "offer"]
    ham_words = ["home", "dinner", "later", "love", "meeting", "tomorrow", "ok", "thanks"]
    rng = np.random.default_rng(0)
    texts, labels = [], []
    for i in range(n):
        words = spam_words if i % 2 else ham_words
        picked = rng.choice(words, size=4, replace=False).tolist() + [f"tok{i % 7}"]
        texts.append("  " + " ".join(picked).upper() + " ")
        labels.append(i % 2)
    return texts, np.array(labels)


# ---------------------------------------------------------------- classifiers

@pytest.mark.parametrize(
    "name,expected", [("linear_svm", LinearSVC), ("multinomial_nb", MultinomialNB), ("rbf_svm", SVC)]
)
def test_build_classifier_returns_unfitted_instance(name: str, expected: type) -> None:
    model = build_classifier(name, {}, 7)  # type: ignore[arg-type]
    assert isinstance(model, expected)
    assert not hasattr(model, "classes_")


def test_seed_goes_to_svms_but_not_naive_bayes() -> None:
    assert build_classifier("linear_svm", {}, 7).random_state == 7
    assert build_classifier("rbf_svm", {}, 7).random_state == 7
    assert "random_state" not in build_classifier("multinomial_nb", {}, 7).get_params()


def test_build_classifier_does_not_mutate_params() -> None:
    params = {"C": 2.0}
    build_classifier("linear_svm", params, 1)
    assert params == {"C": 2.0}


@pytest.mark.parametrize(
    "name,params",
    [("knn", {}), ("linear_svm", {"random_state": 1}), ("rbf_svm", {"kernel": "linear"}),
     ("linear_svm", {"not_a_param": 1}), ("linear_svm", [("C", 1.0)])],
)
def test_build_classifier_rejects_invalid_input(name: str, params: Any) -> None:
    with pytest.raises(ValueError):
        build_classifier(name, params, 1)  # type: ignore[arg-type]


# ------------------------------------------------------------------ pipelines

@pytest.mark.parametrize("branch,k", [("baseline", None), ("chi2", 5), ("svd", 5)])
def test_pipeline_has_the_six_contract_steps(branch: str, k: int | None) -> None:
    pipeline = build_pipeline(_spec(branch, k), CONFIG)
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == STEP_NAMES


def test_pipeline_builds_fresh_objects_each_call() -> None:
    first = build_pipeline(_spec("svd", 5), CONFIG)
    second = build_pipeline(_spec("svd", 5), CONFIG)
    for name in STEP_NAMES:
        step_a, step_b = first.named_steps[name], second.named_steps[name]
        if step_a != "passthrough":
            assert step_a is not step_b


def test_pipeline_uses_protocol_seed() -> None:
    config = copy.deepcopy(CONFIG)
    config["protocol"]["seed"] = 123
    pipeline = build_pipeline(_spec("svd", 5), config)
    assert pipeline.named_steps["classifier"].random_state == 123
    assert pipeline.named_steps["reduce"].random_state == 123


@pytest.mark.parametrize(
    "spec",
    [
        _spec("pca", 5),
        _spec("baseline", 5),
        _spec("chi2", None),
        _spec("chi2", 0),
        _spec("svd", True),  # type: ignore[arg-type]
        _spec("svd", 5, "multinomial_nb", {}),
    ],
)
def test_pipeline_rejects_invalid_specs(spec: ExperimentSpec) -> None:
    with pytest.raises(ValueError):
        build_pipeline(spec, CONFIG)


def test_pipeline_rejects_missing_config_section() -> None:
    config = {key: value for key, value in CONFIG.items() if key != "reduction"}
    with pytest.raises(ValueError):
        build_pipeline(_spec("baseline", None), config)


@pytest.mark.parametrize(
    "branch,k,classifier,params",
    [("baseline", None, "linear_svm", None), ("chi2", 6, "linear_svm", None),
     ("svd", 6, "linear_svm", None), ("chi2", 6, "multinomial_nb", {"alpha": 1.0})],
)
def test_pipeline_fits_and_predicts_on_raw_text(
    branch: str, k: int | None, classifier: str, params: dict[str, Any] | None
) -> None:
    texts, labels = _corpus()
    pipeline = build_pipeline(_spec(branch, k, classifier, params), CONFIG)
    pipeline.fit(texts, labels)
    predictions = pipeline.predict(texts)
    assert predictions.shape == labels.shape
    assert set(np.unique(predictions)) <= {0, 1}
    assert (predictions == labels).mean() >= 0.9
    width = pipeline[:-1].transform(texts).shape[1]
    vocabulary = len(pipeline.named_steps["counts"].vocabulary_)
    assert width == (vocabulary if k is None else k)


def test_svd_branch_rows_are_unit_length_after_normalize() -> None:
    texts, labels = _corpus()
    features = build_pipeline(_spec("svd", 6), CONFIG)[:-1]
    matrix = features.fit_transform(texts, labels)
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms[norms > 0], 1.0)


def test_vocabulary_is_learned_from_training_text_only() -> None:
    texts, labels = _corpus()
    pipeline = build_pipeline(_spec("baseline", None), CONFIG).fit(texts, labels)
    vocabulary = pipeline.named_steps["counts"].vocabulary_
    pipeline.predict(["completelyunseenword free"])
    assert "completelyunseenword" not in vocabulary
    assert vocabulary == pipeline.named_steps["counts"].vocabulary_
