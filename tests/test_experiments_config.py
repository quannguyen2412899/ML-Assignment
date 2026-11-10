"""Tests for config validation, grid expansion and selection (no model fitting)."""

from __future__ import annotations

import copy
import io
import json
from typing import Any

import pandas as pd
import pytest

from sms_spam import experiments as E

BASE: dict[str, Any] = {
    "schema_version": 1,
    "dataset": {"raw_path": "data/raw/SMSSpamCollection", "processed_dir": "data/processed", "format": "uci_tsv"},
    "protocol": {"seed": 42, "test_size": 0.2, "cv_folds": 5, "selection_metric": "f1_spam", "n_jobs": 1},
    "preprocessing": {"unicode_normalization": "NFC", "lowercase": True, "collapse_whitespace": True, "strip": True},
    "representation": {
        "count": {"analyzer": "word", "ngram_range": [1, 1], "lowercase": False, "strip_accents": None,
                  "stop_words": None, "token_pattern": r"(?u)\b\w\w+\b", "min_df": 1, "max_df": 1.0,
                  "max_features": None, "binary": False},
        "tfidf": {"use_idf": True, "smooth_idf": True, "sublinear_tf": False, "norm": "l2"},
    },
    "reduction": {"chi2": {"score_func": "chi2"}, "svd": {"algorithm": "randomized", "n_iter": 5},
                  "normalizer": {"norm": "l2", "copy": True}},
    "experiments": {
        "branches": ["baseline", "chi2", "svd"], "k_values": [50, 100],
        "classifiers": [{"name": "linear_svm", "fixed_params": {"tol": 0.0001}, "grid": {"C": [0.1, 1.0]}}],
    },
    "additional": {"enabled": False,
                   "classifiers": [{"name": "multinomial_nb", "fixed_params": {}, "grid": {"alpha": [1.0]}}]},
    "output": {"metrics_dir": "results/metrics", "figures_dir": "results/figures",
               "models_dir": "models", "save_models": False, "prediction_repeats": 5},
}


def _cfg() -> dict[str, Any]:
    return copy.deepcopy(BASE)


def test_valid_config_passes() -> None:
    E.validate_config(_cfg())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["protocol"].pop("seed"),
        lambda c: c["reduction"]["svd"].update(random_state=1),
        lambda c: c["experiments"]["classifiers"][0]["grid"].update(random_state=[1]),
        lambda c: c["experiments"]["classifiers"][0]["fixed_params"].update(C=1.0),
        lambda c: c["dataset"].update(raw_path="/home/me/data.tsv"),
        lambda c: c["experiments"].update(k_values=[50, 50]),
        lambda c: c.update(schema_version=2),
        lambda c: c.update(extra=1),
    ],
)
def test_invalid_configs_raise_config_error(mutate: Any) -> None:
    config = _cfg()
    mutate(config)
    with pytest.raises(E.ConfigError):
        E.validate_config(config)


def test_expansion_is_deterministic_and_baseline_has_no_k() -> None:
    specs = E.expand_experiments(_cfg())
    assert [s.candidate_id for s in specs] == [s.candidate_id for s in E.expand_experiments(_cfg())]
    assert len(specs) == 2 + 2 * 2 + 2 * 2  # baseline C x2, chi2 k x C, svd k x C
    assert all((s.k is None) == (s.branch == "baseline") for s in specs)
    assert len({s.candidate_id for s in specs}) == len(specs)


def test_additional_disabled_by_default_and_svd_nb_excluded_when_enabled() -> None:
    assert not any(s.classifier == "multinomial_nb" for s in E.expand_experiments(_cfg()))
    config = _cfg()
    config["additional"]["enabled"] = True
    specs, excluded = E.expand_experiments_with_decisions(config)
    assert {(s.branch, s.classifier) for s in specs if s.classifier == "multinomial_nb"} == {
        ("baseline", "multinomial_nb"), ("chi2", "multinomial_nb")}
    assert [(d["branch"], d["classifier"]) for d in excluded] == [("svd", "multinomial_nb")]


def _row(cid: str, branch: str, f1: float, std: float, status: str = "ok") -> dict[str, Any]:
    ok = status == "ok"
    folds = [{"fold_index": i, "metrics": {}, "n_features_before": 1, "n_features_after": 1} for i in range(5)]
    return {"candidate_id": cid, "branch": branch, "classifier": "linear_svm", "k": 10,
            "classifier_params_json": json.dumps({"C": 1.0}), "status": status,
            "error": None if ok else "bad k", "fold_metrics_json": json.dumps(folds if ok else []),
            "mean_accuracy": 0.9 if ok else None, "mean_precision_spam": 0.9 if ok else None,
            "mean_recall_spam": 0.9 if ok else None, "mean_f1_spam": f1 if ok else None,
            "std_f1_spam": std if ok else None, "cv_seconds": 1.0}


def test_select_best_applies_f1_then_std_then_id() -> None:
    frame = pd.DataFrame([
        _row("b", "chi2", 0.95, 0.02), _row("a", "chi2", 0.95, 0.02),  # full tie -> smaller id
        _row("c", "chi2", 0.94, 0.00),
        _row("z", "svd", 0.90, 0.05), _row("y", "svd", 0.90, 0.01),    # tie on f1 -> lower std
        _row("x", "svd", 0.99, 0.0, status="invalid"),                 # invalid never wins
    ])
    assert [s.candidate_id for s in E.select_best(frame)] == ["a", "y"]


def test_select_best_survives_csv_round_trip() -> None:
    frame = pd.DataFrame([_row("a", "chi2", 0.9, 0.1), _row("b", "chi2", 0.8, 0.1, "invalid")])
    reread = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
    assert [s.candidate_id for s in E.select_best(reread)] == ["a"]


def test_select_best_stops_when_a_pair_has_no_valid_candidate() -> None:
    frame = pd.DataFrame([_row("a", "chi2", 0.9, 0.1), _row("b", "svd", 0.0, 0.0, "invalid")])
    with pytest.raises(E.NoValidCandidateError):
        E.select_best(frame)
