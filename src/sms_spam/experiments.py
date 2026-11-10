"""Experiment orchestration: config, grid expansion, CV, selection, artifacts, CLI.

This module drives the ML modules; it never re-implements a pipeline step.

Phases
------
``cv``     create or load the shared split, cross-validate every candidate on the
           *training* set only, pick one winner per (branch, classifier) and write
           ``selection.json``. The test set is never touched.
``final``  load a previously written ``selection.json``, verify it against the
           current config and split fingerprints, then evaluate only the selected
           specs on the held-out test set. No new search happens here.

Every phase writes into a fresh ``results/metrics/<run_id>/`` directory and
refuses to overwrite existing artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import logging
import math
import os
import platform
import sys
import time
import uuid
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final, TypeAlias

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .contracts import Config, DatasetSplit, ExperimentSpec, FinalEvaluation, Fold, Phase
from .data import load_data, load_split, make_split, prepare_data, save_split
from .evaluation import compute_metrics, evaluate_final
from .pipelines import build_pipeline
from .reduction import InvalidComponentCountError, parse_reduction_settings

__all__ = [
    "ConfigError",
    "CvResultsError",
    "NoValidCandidateError",
    "SelectionError",
    "SplitMismatchError",
    "cross_validate",
    "expand_experiments",
    "expand_experiments_with_decisions",
    "find_project_root",
    "load_config",
    "main",
    "run",
    "save_results",
    "select_best",
]

logger = logging.getLogger(__name__)

JsonObject: TypeAlias = dict[str, Any]
FinalResult: TypeAlias = tuple[ExperimentSpec, FinalEvaluation]

# ==========================================
# Constants
# ==========================================

SCHEMA_VERSION: Final[int] = 1
BRANCHES: Final[tuple[str, ...]] = ("baseline", "chi2", "svd")
CLASSIFIERS: Final[tuple[str, ...]] = ("linear_svm", "multinomial_nb", "rbf_svm")
PHASES: Final[tuple[str, ...]] = ("cv", "final")
METRIC_KEYS: Final[tuple[str, ...]] = ("accuracy", "precision_spam", "recall_spam", "f1_spam")
FORBIDDEN_PARAM_KEYS: Final[frozenset[str]] = frozenset({"random_state"})
SPLIT_FILE_NAME: Final[str] = "split.json"

CV_RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "candidate_id", "branch", "classifier", "k", "classifier_params_json", "status", "error",
    "fold_metrics_json", "mean_accuracy", "mean_precision_spam", "mean_recall_spam",
    "mean_f1_spam", "std_f1_spam", "cv_seconds",
)
TEST_RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "candidate_id", "branch", "classifier", "k", "classifier_params_json",
    "n_train", "n_test", "n_features_before", "n_features_after",
    "accuracy", "precision_spam", "recall_spam", "f1_spam", "confusion_matrix_json",
    "pipeline_fit_seconds", "feature_transform_seconds", "classifier_predict_seconds",
    "pipeline_predict_seconds", "total_fit_predict_seconds",
)
PREDICTION_COLUMNS: Final[tuple[str, ...]] = ("candidate_id", "sample_id", "y_true", "y_pred")
TIMING_KEYS: Final[tuple[str, ...]] = (
    "pipeline_fit_seconds", "feature_transform_seconds", "classifier_predict_seconds",
    "pipeline_predict_seconds", "total_fit_predict_seconds",
)
SELECTION_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "source_cv_run_id", "prepared_data_sha256", "config_sha256", "selected"}
)
_TRACKED_PACKAGES: Final[tuple[str, ...]] = (
    "scikit-learn", "numpy", "scipy", "pandas", "joblib",
)


# ==========================================
# Errors
# ==========================================


class ConfigError(ValueError):
    """The experiment configuration is missing keys, mistyped, or unsupported."""


class CvResultsError(ValueError):
    """A CV results table is malformed or internally inconsistent."""


class SelectionError(ValueError):
    """Model selection failed, or a selection file does not match the run context."""


class NoValidCandidateError(SelectionError):
    """Every candidate of a (branch, classifier) pair is invalid."""


class SplitMismatchError(ValueError):
    """A saved split does not correspond to the current config or raw data."""


# ==========================================
# Small utilities (JSON, hashing, logging)
# ==========================================


def _log_event(level: int, event: str, **fields: Any) -> None:
    """Emit a single-line structured log record (``event`` + sorted JSON fields)."""
    logger.log(level, "%s %s", event, json.dumps(fields, sort_keys=True, default=str))


def _to_jsonable(value: Any) -> Any:
    """Convert NumPy/Path/tuple values to strict JSON types.

    Raises:
        ValueError: On NaN/Infinity (JSON has no representation) or unsupported types.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Non-finite number {number!r} cannot be stored in JSON")
        return number
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    raise ValueError(f"Value of type {type(value).__name__} is not JSON-serialisable")


def canonical_json(value: Any) -> str:
    """Serialise ``value`` deterministically (sorted keys, compact, UTF-8 friendly)."""
    return json.dumps(
        _to_jsonable(value), sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False,
    )


def pretty_json(value: Any) -> str:
    """Serialise ``value`` as indented strict JSON for human-readable artifacts."""
    return json.dumps(
        _to_jsonable(value), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n"


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_sha256(config: Mapping[str, Any]) -> str:
    """Return the contract fingerprint of a config (sorted keys, compact JSON)."""
    return sha256_text(canonical_json(config))


def _field(obj: Any, name: str) -> Any:
    """Read ``name`` from a mapping or an attribute-style record.

    Raises:
        ValueError: If the field is absent, so schema drift fails loudly.
    """
    if isinstance(obj, Mapping):
        if name not in obj:
            raise ValueError(f"Missing field '{name}' in {type(obj).__name__}")
        return obj[name]
    if not hasattr(obj, name):
        raise ValueError(f"Missing field '{name}' in {type(obj).__name__}")
    return getattr(obj, name)


# ==========================================
# Configuration loading and validation
# ==========================================


def find_project_root(start: Path | None = None) -> Path:
    """Locate the directory containing ``pyproject.toml``.

    Searches ``start`` (if given), the current directory, then this file's
    location, so it works from the CLI, notebooks and editable installs.

    Args:
        start: Optional directory to search upwards from first.

    Returns:
        The project root.

    Raises:
        FileNotFoundError: If no ancestor contains ``pyproject.toml``.
    """
    bases: list[Path] = []
    if start is not None:
        bases.append(Path(start).resolve())
    bases.extend([Path.cwd().resolve(), Path(__file__).resolve().parent])
    for base in bases:
        for candidate in (base, *base.parents):
            if (candidate / "pyproject.toml").is_file():
                return candidate
    raise FileNotFoundError("Could not find pyproject.toml in any parent directory")


def _reject_json_constant(token: str) -> Any:
    raise ConfigError(f"Config contains non-standard JSON constant {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that fails on repeated keys instead of keeping the last."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"Duplicate key '{key}' in config")
        result[key] = value
    return result


def _check_keys(
    section: Any, name: str, required: Iterable[str], optional: Iterable[str] = ()
) -> Mapping[str, Any]:
    """Require ``section`` to be an object whose keys are within required+optional."""
    if not isinstance(section, Mapping):
        raise ConfigError(f"'{name}' must be a JSON object, got {type(section).__name__}")
    required_set, optional_set = set(required), set(optional)
    missing = sorted(required_set - section.keys())
    unknown = sorted(set(section) - required_set - optional_set)
    if missing:
        raise ConfigError(f"'{name}' is missing required keys: {missing}")
    if unknown:
        raise ConfigError(f"'{name}' has unsupported keys: {unknown}")
    return section


def _int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"'{name}' must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"'{name}' must be >= {minimum}, got {value}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"'{name}' must be a boolean, got {value!r}")
    return value


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"'{name}' must be a non-empty string, got {value!r}")
    return value


def _relative_path(value: Any, name: str) -> str:
    """Require a non-empty relative path (absolute paths are machine-specific)."""
    text = _str(value, name)
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute():
        raise ConfigError(f"'{name}' must be a relative path, got {text!r}")
    return text


def _validate_classifier_entries(entries: Any, name: str) -> None:
    if not isinstance(entries, list):
        raise ConfigError(f"'{name}' must be a list")
    for index, entry in enumerate(entries):
        label = f"{name}[{index}]"
        _check_keys(entry, label, {"name", "fixed_params", "grid"}, {"branches"})
        if entry["name"] not in CLASSIFIERS:
            raise ConfigError(f"'{label}.name' must be one of {CLASSIFIERS}, got {entry['name']!r}")
        fixed, grid = entry["fixed_params"], entry["grid"]
        if not isinstance(fixed, Mapping) or not isinstance(grid, Mapping):
            raise ConfigError(f"'{label}.fixed_params' and '{label}.grid' must be objects")
        overlap = sorted(set(fixed) & set(grid))
        if overlap:
            raise ConfigError(f"'{label}' repeats keys in fixed_params and grid: {overlap}")
        forbidden = sorted((set(fixed) | set(grid)) & FORBIDDEN_PARAM_KEYS)
        if forbidden:
            raise ConfigError(
                f"'{label}' must not set {forbidden}; the seed comes from protocol.seed"
            )
        for key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"'{label}.grid.{key}' must be a non-empty list")
            if not all(v is None or isinstance(v, (bool, int, float, str)) for v in values):
                raise ConfigError(f"'{label}.grid.{key}' must contain only JSON scalars")
        if "branches" in entry:
            branches = entry["branches"]
            if (
                not isinstance(branches, list) or not branches
                or len(set(branches)) != len(branches)
                or not set(branches) <= set(BRANCHES)
            ):
                raise ConfigError(f"'{label}.branches' must be a unique non-empty subset of {BRANCHES}")


def validate_config(raw: Any) -> None:
    """Validate the full config schema (version 1).

    Missing, mistyped or unsupported keys raise :class:`ConfigError`; no default
    ever fills a required key.

    Args:
        raw: Parsed JSON document.

    Raises:
        ConfigError: On any schema violation.
    """
    top = _check_keys(
        raw, "config",
        {"schema_version", "dataset", "protocol", "preprocessing", "representation",
         "reduction", "experiments", "additional", "output"},
    )
    if _int(top["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"Unsupported schema_version {top['schema_version']}; expected {SCHEMA_VERSION}")

    dataset = _check_keys(top["dataset"], "dataset", {"raw_path", "processed_dir", "format"})
    _relative_path(dataset["raw_path"], "dataset.raw_path")
    _relative_path(dataset["processed_dir"], "dataset.processed_dir")
    if dataset["format"] != "uci_tsv":
        raise ConfigError(f"dataset.format must be 'uci_tsv', got {dataset['format']!r}")

    protocol = _check_keys(
        top["protocol"], "protocol",
        {"seed", "test_size", "cv_folds", "selection_metric", "n_jobs"},
    )
    seed = _int(protocol["seed"], "protocol.seed", minimum=0)
    if seed > 2**32 - 1:
        raise ConfigError("protocol.seed must fit in 32 bits")
    test_size = protocol["test_size"]
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ConfigError(f"protocol.test_size must be in (0, 1), got {test_size!r}")
    _int(protocol["cv_folds"], "protocol.cv_folds", minimum=2)
    if protocol["selection_metric"] != "f1_spam":
        raise ConfigError("protocol.selection_metric must be 'f1_spam'")
    _int(protocol["n_jobs"], "protocol.n_jobs", minimum=1)

    prep = _check_keys(
        top["preprocessing"], "preprocessing",
        {"unicode_normalization", "lowercase", "collapse_whitespace", "strip"},
    )
    _str(prep["unicode_normalization"], "preprocessing.unicode_normalization")
    for key in ("lowercase", "collapse_whitespace", "strip"):
        _bool(prep[key], f"preprocessing.{key}")

    rep = _check_keys(top["representation"], "representation", {"count", "tfidf"})
    count = _check_keys(
        rep["count"], "representation.count",
        {"analyzer", "ngram_range", "lowercase", "strip_accents", "stop_words",
         "token_pattern", "min_df", "max_df", "max_features", "binary"},
    )
    ngram = count["ngram_range"]
    if not (isinstance(ngram, list) and len(ngram) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in ngram)
            and ngram[0] <= ngram[1]):
        raise ConfigError(f"representation.count.ngram_range must be [min, max] integers, got {ngram!r}")
    _str(count["analyzer"], "representation.count.analyzer")
    _str(count["token_pattern"], "representation.count.token_pattern")
    _bool(count["lowercase"], "representation.count.lowercase")
    _bool(count["binary"], "representation.count.binary")
    tfidf = _check_keys(
        rep["tfidf"], "representation.tfidf", {"use_idf", "smooth_idf", "sublinear_tf", "norm"}
    )
    for key in ("use_idf", "smooth_idf", "sublinear_tf"):
        _bool(tfidf[key], f"representation.tfidf.{key}")
    _str(tfidf["norm"], "representation.tfidf.norm")

    try:
        parse_reduction_settings(top["reduction"])
    except ValueError as exc:  # single source of truth for reduction rules
        raise ConfigError(str(exc)) from exc

    experiments = _check_keys(
        top["experiments"], "experiments", {"branches", "k_values", "classifiers"}
    )
    branches = experiments["branches"]
    if (not isinstance(branches, list) or not branches or len(set(branches)) != len(branches)
            or not set(branches) <= set(BRANCHES)):
        raise ConfigError(f"experiments.branches must be a unique non-empty subset of {BRANCHES}")
    k_values = experiments["k_values"]
    if not isinstance(k_values, list) or not k_values or len(set(k_values)) != len(k_values):
        raise ConfigError("experiments.k_values must be a unique non-empty list")
    for index, k in enumerate(k_values):
        _int(k, f"experiments.k_values[{index}]", minimum=1)
    _validate_classifier_entries(experiments["classifiers"], "experiments.classifiers")
    if not experiments["classifiers"]:
        raise ConfigError("experiments.classifiers must not be empty")

    additional = _check_keys(top["additional"], "additional", {"enabled", "classifiers"})
    _bool(additional["enabled"], "additional.enabled")
    _validate_classifier_entries(additional["classifiers"], "additional.classifiers")

    output = _check_keys(
        top["output"], "output",
        {"metrics_dir", "figures_dir", "models_dir", "save_models", "prediction_repeats"},
    )
    for key in ("metrics_dir", "figures_dir", "models_dir"):
        _relative_path(output[key], f"output.{key}")
    _bool(output["save_models"], "output.save_models")
    _int(output["prediction_repeats"], "output.prediction_repeats", minimum=1)


def load_config(path: Path) -> Config:
    """Read and validate a JSON experiment config.

    Args:
        path: Location of the config file.

    Returns:
        The parsed, validated config as a plain ``dict``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ConfigError: On invalid JSON, duplicate keys, NaN/Infinity, or any schema
            violation (missing/unknown keys, wrong types, unsupported values).
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(
                handle,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_json_constant,
            )
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {config_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Config {config_path} is not valid UTF-8: {exc}") from exc
    validate_config(raw)
    return raw


# ==========================================
# Grid expansion
# ==========================================


def make_candidate_id(
    branch: str, classifier: str, k: int | None, params: Mapping[str, Any]
) -> str:
    """Build a stable, human-skimmable candidate id.

    The digest covers the canonical JSON of all four inputs, so identical inputs
    always produce the same id and any differing parameter produces another one.
    """
    digest = sha256_text(
        canonical_json({"branch": branch, "classifier": classifier, "k": k, "params": params})
    )[:10]
    return f"{branch}_{classifier}_k{'na' if k is None else k}_{digest}"


def _incompatibility(branch: str, classifier: str) -> str | None:
    """Return the reason a (branch, classifier) pair is invalid, or ``None``."""
    if branch == "svd" and classifier == "multinomial_nb":
        return "MultinomialNB needs non-negative input; TruncatedSVD output can be negative"
    return None


def expand_experiments_with_decisions(
    config: Mapping[str, Any],
) -> tuple[list[ExperimentSpec], list[JsonObject]]:
    """Expand the config into candidates and report excluded combinations.

    Order is deterministic: classifier blocks in file order, then branches, then
    ``k_values``, then the Cartesian product of the grid with keys sorted.
    ``additional`` blocks are included only when ``additional.enabled`` is true.

    Args:
        config: A validated config.

    Returns:
        ``(specs, excluded)`` where ``excluded`` lists dropped (branch, classifier)
        pairs with reasons, for the manifest.

    Raises:
        ConfigError: If two candidates share an id (duplicate classifier blocks).
    """
    experiments = config["experiments"]
    blocks: list[tuple[str, Mapping[str, Any]]] = [
        ("experiments", entry) for entry in experiments["classifiers"]
    ]
    if config["additional"]["enabled"]:
        blocks.extend(("additional", entry) for entry in config["additional"]["classifiers"])

    specs: list[ExperimentSpec] = []
    excluded: list[JsonObject] = []
    seen: set[str] = set()
    for source, entry in blocks:
        classifier = entry["name"]
        fixed, grid = entry["fixed_params"], entry["grid"]
        grid_keys = sorted(grid)
        combos = [
            dict(zip(grid_keys, values, strict=True))
            for values in itertools.product(*(grid[key] for key in grid_keys))
        ]
        for branch in entry.get("branches", experiments["branches"]):
            reason = _incompatibility(branch, classifier)
            if reason is not None:
                excluded.append(
                    {"source": source, "branch": branch, "classifier": classifier, "reason": reason}
                )
                _log_event(logging.INFO, "combination_excluded", branch=branch, classifier=classifier)
                continue
            ks: list[int | None] = [None] if branch == "baseline" else list(experiments["k_values"])
            for k in ks:
                for combo in combos:
                    params = dict(sorted({**fixed, **combo}.items()))
                    candidate_id = make_candidate_id(branch, classifier, k, params)
                    if candidate_id in seen:
                        raise ConfigError(
                            f"Duplicate candidate {candidate_id} "
                            f"({branch}/{classifier}/k={k}/{params}); check duplicated classifier blocks"
                        )
                    seen.add(candidate_id)
                    specs.append(
                        ExperimentSpec(
                            candidate_id=candidate_id, branch=branch, classifier=classifier,
                            k=k, classifier_params=params,
                        )
                    )
    if not specs:
        raise ConfigError("Configuration expands to zero candidates")
    return specs, excluded


def expand_experiments(config: Config) -> list[ExperimentSpec]:
    """Expand the config into the list of candidate specs.

    See :func:`expand_experiments_with_decisions` for ordering and edge cases.

    Args:
        config: A validated config.

    Returns:
        All candidate :class:`ExperimentSpec` objects.

    Raises:
        ConfigError: If the expansion is empty or contains duplicate candidates.
    """
    return expand_experiments_with_decisions(config)[0]


def _spec_to_dict(spec: ExperimentSpec) -> JsonObject:
    """Serialise a spec to the JSON shape used by ``selection.json``."""
    return {
        "candidate_id": spec.candidate_id,
        "branch": spec.branch,
        "classifier": spec.classifier,
        "k": None if spec.k is None else int(spec.k),
        "classifier_params": _to_jsonable(dict(spec.classifier_params)),
    }


def _spec_from_dict(payload: Any) -> ExperimentSpec:
    obj = _check_keys(
        payload, "selected[]", {"candidate_id", "branch", "classifier", "k", "classifier_params"}
    )
    if not isinstance(obj["classifier_params"], Mapping):
        raise SelectionError("selected[].classifier_params must be an object")
    return ExperimentSpec(
        candidate_id=obj["candidate_id"], branch=obj["branch"], classifier=obj["classifier"],
        k=obj["k"], classifier_params=dict(obj["classifier_params"]),
    )


# ==========================================
# Cross-validation
# ==========================================

FoldPositions: TypeAlias = tuple[np.ndarray, np.ndarray]


def _prepare_folds(
    folds: Sequence[tuple[Sequence[int], Sequence[int]]], labels: np.ndarray, expected: int
) -> list[FoldPositions]:
    """Validate fold positions against the train labels and normalise to arrays."""
    n = len(labels)
    if len(folds) != expected:
        raise ValueError(f"Expected {expected} CV folds (protocol.cv_folds), got {len(folds)}")
    prepared: list[FoldPositions] = []
    coverage = np.zeros(n, dtype=np.int64)
    for index, pair in enumerate(folds):
        if len(pair) != 2:
            raise ValueError(f"Fold {index} must be a (train_positions, validation_positions) pair")
        tr = np.asarray(pair[0], dtype=np.int64)
        va = np.asarray(pair[1], dtype=np.int64)
        for name, arr in (("train", tr), ("validation", va)):
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"Fold {index} {name} positions must be a non-empty 1-D list")
            if arr.min() < 0 or arr.max() >= n:
                raise ValueError(f"Fold {index} {name} positions fall outside the train set [0, {n})")
            if np.unique(arr).size != arr.size:
                raise ValueError(f"Fold {index} {name} positions contain duplicates")
        if np.intersect1d(tr, va).size:
            raise ValueError(f"Fold {index}: train and validation positions overlap")
        for name, arr in (("train", tr), ("validation", va)):
            if np.unique(labels[arr]).size < 2:
                raise ValueError(f"Fold {index} {name} part does not contain both classes")
        coverage[va] += 1
        prepared.append((tr, va))
    if not np.all(coverage == 1):
        raise ValueError("Validation folds must cover every training sample exactly once")
    return prepared


def _feature_counts(pipeline: Any) -> tuple[int, int]:
    """Read feature counts before/after reduction from a *fitted* pipeline.

    Raises:
        ValueError: If the reduce step type is not recognised.
    """
    before = len(pipeline.named_steps["counts"].vocabulary_)
    reducer = pipeline.named_steps["reduce"]
    if isinstance(reducer, str):  # "passthrough"
        return before, before
    if hasattr(reducer, "get_support"):
        return before, int(np.count_nonzero(reducer.get_support()))
    if hasattr(reducer, "components_"):
        return before, int(reducer.components_.shape[0])
    raise ValueError(f"Cannot infer output width of reduce step {type(reducer).__name__}")


def _confusion_matrix_list(matrix: Any) -> list[list[int]]:
    array = np.asarray(matrix)
    if array.shape != (2, 2):
        raise ValueError(f"Confusion matrix must be 2x2, got shape {array.shape}")
    return [[int(v) for v in row] for row in array]


def _metrics_payload(metrics: Any) -> JsonObject:
    payload: JsonObject = {key: float(_field(metrics, key)) for key in METRIC_KEYS}
    payload["confusion_matrix"] = _confusion_matrix_list(_field(metrics, "confusion_matrix"))
    return payload


def _fit_predict_recording(
    pipeline: Any, x_train: list[str], y_train: list[int], x_val: list[str],
    *, candidate_id: str, fold_index: int, sink: list[JsonObject],
) -> list[int]:
    """Fit and predict, capturing warnings so convergence problems are not lost.

    ``max_iter`` hits do not raise in sklearn; they surface only as
    ``ConvergenceWarning``. They are logged and returned through ``sink`` so the
    manifest can document unconverged candidates instead of hiding them.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_val)
    reported: set[tuple[str, str]] = set()
    for item in caught:
        key = (item.category.__name__, str(item.message))
        if key in reported:
            continue
        reported.add(key)
        if issubclass(item.category, ConvergenceWarning):
            sink.append({"candidate_id": candidate_id, "fold_index": fold_index,
                         "message": str(item.message)})
        _log_event(logging.WARNING, "fit_warning", candidate_id=candidate_id,
                   fold_index=fold_index, category=item.category.__name__,
                   message=str(item.message))
    return [int(v) for v in predicted]


def _invalid_row(spec: ExperimentSpec, error: str, seconds: float) -> JsonObject:
    row: JsonObject = {column: None for column in CV_RESULT_COLUMNS}
    row.update(
        candidate_id=spec.candidate_id, branch=spec.branch, classifier=spec.classifier,
        k=spec.k, classifier_params_json=canonical_json(dict(spec.classifier_params)),
        status="invalid", error=error, fold_metrics_json="[]", cv_seconds=seconds,
    )
    return row


def _evaluate_candidate(
    spec: ExperimentSpec, texts: list[str], labels: np.ndarray,
    folds: list[FoldPositions], config: Mapping[str, Any], sink: list[JsonObject],
) -> JsonObject:
    """Cross-validate one candidate; only infeasible ``k`` becomes ``invalid``."""
    started = time.perf_counter()
    fold_records: list[JsonObject] = []
    for fold_index, (tr, va) in enumerate(folds):
        pipeline = build_pipeline(spec, config)  # fresh object per fold: no state leaks
        x_tr, y_tr = [texts[i] for i in tr], [int(v) for v in labels[tr]]
        x_va, y_va = [texts[i] for i in va], [int(v) for v in labels[va]]
        try:
            predicted = _fit_predict_recording(
                pipeline, x_tr, y_tr, x_va,
                candidate_id=spec.candidate_id, fold_index=fold_index, sink=sink,
            )
        except InvalidComponentCountError as exc:
            _log_event(logging.WARNING, "candidate_invalid", candidate_id=spec.candidate_id,
                       fold_index=fold_index, error=str(exc))
            return _invalid_row(spec, f"fold {fold_index}: {exc}", time.perf_counter() - started)
        if len(predicted) != len(y_va):
            raise ValueError(
                f"{spec.candidate_id}: predicted {len(predicted)} labels for {len(y_va)} samples"
            )
        before, after = _feature_counts(pipeline)
        fold_records.append({
            "fold_index": fold_index,
            "metrics": _metrics_payload(compute_metrics(y_va, predicted)),
            "n_features_before": before,
            "n_features_after": after,
        })

    def column(key: str) -> np.ndarray:
        return np.asarray([rec["metrics"][key] for rec in fold_records], dtype=np.float64)

    row: JsonObject = {
        "candidate_id": spec.candidate_id, "branch": spec.branch, "classifier": spec.classifier,
        "k": spec.k, "classifier_params_json": canonical_json(dict(spec.classifier_params)),
        "status": "ok", "error": None, "fold_metrics_json": canonical_json(fold_records),
        "mean_accuracy": float(column("accuracy").mean()),
        "mean_precision_spam": float(column("precision_spam").mean()),
        "mean_recall_spam": float(column("recall_spam").mean()),
        "mean_f1_spam": float(column("f1_spam").mean()),
        "std_f1_spam": float(column("f1_spam").std(ddof=0)),  # population std per design.md
        "cv_seconds": time.perf_counter() - started,
    }
    for key in ("mean_accuracy", "mean_precision_spam", "mean_recall_spam",
                "mean_f1_spam", "std_f1_spam"):
        if not math.isfinite(row[key]):
            raise ValueError(f"{spec.candidate_id}: non-finite {key}")
    return row


def cross_validate(
    specs: list[ExperimentSpec],
    train: pd.DataFrame,
    folds: list[Fold],
    config: Config,
) -> pd.DataFrame:
    """Cross-validate every candidate on the shared folds of the training set.

    Test data is not an input, so it cannot influence selection. Every candidate
    and fold gets a brand-new pipeline, so vocabulary/IDF/chi2/SVD are learned from
    the training part of each fold only.

    Args:
        specs: Candidates to evaluate; ids must be unique.
        train: Canonical training frame (``sample_id``, ``text``, ``label``) with a
            0..n-1 index.
        folds: ``(train_positions, validation_positions)`` pairs relative to
            ``train`` (``.iloc`` semantics), shared by all candidates.
        config: A validated config.

    Returns:
        DataFrame with :data:`CV_RESULT_COLUMNS`, one row per candidate. Convergence
        warnings are exposed in ``frame.attrs["convergence_warnings"]``.

    Raises:
        ValueError: On empty/duplicate specs, malformed train data or folds, a
            fold lacking one class, or any failure other than infeasible ``k``.

    Edge cases:
        A candidate whose ``k`` is infeasible on any fold is recorded with
        ``status="invalid"`` and blank aggregates; it is never scored as 0.
    """
    spec_list = list(specs)
    if not spec_list:
        raise ValueError("cross_validate requires at least one spec")
    ids = [spec.candidate_id for spec in spec_list]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate ids must be unique")
    if not isinstance(train, pd.DataFrame) or not {"text", "label"} <= set(train.columns):
        raise ValueError("train must be a DataFrame with 'text' and 'label' columns")
    if train.empty:
        raise ValueError("train is empty")
    labels = train["label"].to_numpy()
    if not set(np.unique(labels).tolist()) <= {0, 1}:
        raise ValueError("train labels must be 0/1")
    texts = [str(t) for t in train["text"].tolist()]
    fold_arrays = _prepare_folds(folds, labels, int(config["protocol"]["cv_folds"]))

    rows: list[JsonObject] = []
    sink: list[JsonObject] = []
    for index, spec in enumerate(spec_list, start=1):
        row = _evaluate_candidate(spec, texts, labels, fold_arrays, config, sink)
        rows.append(row)
        _log_event(logging.INFO, "candidate_done", candidate_id=spec.candidate_id,
                   progress=f"{index}/{len(spec_list)}", status=row["status"],
                   mean_f1_spam=row["mean_f1_spam"])
    frame = pd.DataFrame(rows, columns=list(CV_RESULT_COLUMNS))
    frame["k"] = frame["k"].astype("Int64")
    for column in ("mean_accuracy", "mean_precision_spam", "mean_recall_spam",
                   "mean_f1_spam", "std_f1_spam", "cv_seconds"):
        frame[column] = frame[column].astype("float64")
    frame.attrs["convergence_warnings"] = sink
    return frame


# ==========================================
# Model selection
# ==========================================


def _optional_k(value: Any) -> int | None:
    """Normalise ``k`` read back from CSV (NaN/NA/float) to ``int | None``."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    number = float(value)
    if not number.is_integer():
        raise CvResultsError(f"k must be an integer, got {value!r}")
    return int(number)


def _parse_fold_indices(raw: Any, candidate_id: str) -> list[int]:
    try:
        folds = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise CvResultsError(f"{candidate_id}: fold_metrics_json is not valid JSON") from exc
    if not isinstance(folds, list) or not folds:
        raise CvResultsError(f"{candidate_id}: status=ok but no fold metrics")
    indices = [rec.get("fold_index") if isinstance(rec, dict) else None for rec in folds]
    if sorted(i for i in indices if isinstance(i, int)) != list(range(len(folds))):
        raise CvResultsError(f"{candidate_id}: fold indices must be exactly 0..{len(folds) - 1}")
    return list(range(len(folds)))


def select_best(cv_results: pd.DataFrame) -> list[ExperimentSpec]:
    """Pick the winning candidate for every (branch, classifier) pair.

    Rules (design.md): highest ``mean_f1_spam``; ties go to lower ``std_f1_spam``,
    then to the lexicographically smaller ``candidate_id``. Only ``status=ok`` rows
    with a complete, consistent set of folds compete. Test data is never consulted.

    Works equally on a fresh frame and on one re-read from ``cv_results.csv``.

    Args:
        cv_results: Table following the ``cv_results.csv`` schema.

    Returns:
        One :class:`ExperimentSpec` per pair, in first-appearance order.

    Raises:
        CvResultsError: If columns are missing or a row is inconsistent.
        NoValidCandidateError: If some pair has no valid candidate.
    """
    missing = [c for c in CV_RESULT_COLUMNS if c not in cv_results.columns]
    if missing:
        raise CvResultsError(f"cv_results is missing columns: {missing}")
    if cv_results.empty:
        raise CvResultsError("cv_results is empty")

    groups: dict[tuple[str, str], list[JsonObject]] = {}
    fold_counts: set[int] = set()
    for record in cv_results.to_dict("records"):
        status = record["status"]
        if status not in ("ok", "invalid"):
            raise CvResultsError(f"{record['candidate_id']}: unknown status {status!r}")
        groups.setdefault((record["branch"], record["classifier"]), [])
        if status == "invalid":
            continue
        for key in ("mean_f1_spam", "std_f1_spam"):
            value = record[key]
            if pd.isna(value) or not math.isfinite(float(value)):
                raise CvResultsError(f"{record['candidate_id']}: status=ok but {key} is not finite")
        fold_counts.add(len(_parse_fold_indices(record["fold_metrics_json"], record["candidate_id"])))
        groups[(record["branch"], record["classifier"])].append(record)
    if len(fold_counts) > 1:
        raise CvResultsError(f"Candidates report different fold counts: {sorted(fold_counts)}")

    winners: list[ExperimentSpec] = []
    for (branch, classifier), valid in groups.items():
        if not valid:
            raise NoValidCandidateError(
                f"No valid candidate for branch={branch!r}, classifier={classifier!r}"
            )
        # Rounding absorbs last-ulp float noise so genuine ties reach the tie-breakers.
        best = min(
            valid,
            key=lambda r: (-round(float(r["mean_f1_spam"]), 12),
                           round(float(r["std_f1_spam"]), 12), str(r["candidate_id"])),
        )
        try:
            params = json.loads(best["classifier_params_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise CvResultsError(f"{best['candidate_id']}: classifier_params_json invalid") from exc
        if not isinstance(params, dict):
            raise CvResultsError(f"{best['candidate_id']}: classifier_params_json must be an object")
        winners.append(
            ExperimentSpec(
                candidate_id=str(best["candidate_id"]), branch=branch, classifier=classifier,
                k=_optional_k(best["k"]), classifier_params=params,
            )
        )
        _log_event(logging.INFO, "candidate_selected", branch=branch, classifier=classifier,
                   candidate_id=best["candidate_id"], mean_f1_spam=float(best["mean_f1_spam"]))
    return winners


# ==========================================
# Manifest helpers
# ==========================================


def _qualified_name(obj: Any) -> str:
    target = obj if isinstance(obj, type) else type(obj)
    return f"{target.__module__}.{target.__qualname__}"


def _serialize_param(value: Any) -> Any:
    """Serialise a constructor parameter per the contract (no addresses, no fitted state)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else repr(number)
    if isinstance(value, (list, tuple)):
        return [_serialize_param(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _serialize_param(v) for k, v in value.items()}
    if hasattr(value, "get_params"):
        return {"class": _qualified_name(value),
                "params": _serialize_param(value.get_params(deep=False))}
    if callable(value):
        module = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", None)
        return f"{module}.{name}" if module and name else _qualified_name(value)
    return _qualified_name(value)


def _resolved_parameters(
    specs: Iterable[ExperimentSpec], config: Mapping[str, Any]
) -> dict[str, list[JsonObject]]:
    """Record the constructor parameters actually used by every step of every candidate."""
    resolved: dict[str, list[JsonObject]] = {}
    for spec in specs:
        steps: list[JsonObject] = []
        for name, step in build_pipeline(spec, config).steps:
            if isinstance(step, str):
                steps.append({"step": name, "class": step, "params": {}})
            else:
                steps.append({"step": name, "class": _qualified_name(step),
                              "params": _serialize_param(step.get_params(deep=False))})
        resolved[spec.candidate_id] = steps
    return resolved


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _environment(config: Mapping[str, Any]) -> JsonObject:
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0], "python_implementation": platform.python_implementation(),
        "n_jobs": config["protocol"]["n_jobs"],
    }


def _timing_protocol(config: Mapping[str, Any]) -> JsonObject:
    return {
        "clock": "time.perf_counter", "unit": "seconds", "warmup_runs": 1,
        "prediction_repeats": config["output"]["prediction_repeats"], "aggregation": "median",
        "total_fit_predict_seconds": "pipeline_fit_seconds + pipeline_predict_seconds",
    }


def _fitted_diagnostics(pipeline: Any) -> JsonObject:
    """Capture solver facts (iterations, resolved ``dual``) that explain timings."""
    classifier = pipeline.named_steps["classifier"]
    diagnostics: JsonObject = {}
    for attribute in ("n_iter_", "dual_"):
        if hasattr(classifier, attribute):
            diagnostics[attribute] = _to_jsonable(getattr(classifier, attribute))
    return diagnostics


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _resolve_inside_root(root: Path, relative: str, label: str) -> Path:
    """Resolve a config-relative path and refuse escapes from the project root."""
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ConfigError(f"{label}={relative!r} resolves outside the project root")
    return resolved


# ==========================================
# Artifact writing (exclusive: never overwrite)
# ==========================================


def _write_text_exclusive(path: Path, text: str) -> None:
    """Create ``path`` with ``text``; raise ``FileExistsError`` if it already exists."""
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _frame_to_csv(frame: pd.DataFrame) -> str:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def _test_results_frame(final_results: Sequence[FinalResult], split: DatasetSplit) -> pd.DataFrame:
    rows: list[JsonObject] = []
    for spec, evaluation in final_results:
        metrics, timings = _field(evaluation, "metrics"), _field(evaluation, "timings")
        row: JsonObject = {
            "candidate_id": spec.candidate_id, "branch": spec.branch,
            "classifier": spec.classifier, "k": spec.k,
            "classifier_params_json": canonical_json(dict(spec.classifier_params)),
            "n_train": len(split.train), "n_test": len(split.test),
            "n_features_before": int(_field(evaluation, "n_features_before")),
            "n_features_after": int(_field(evaluation, "n_features_after")),
            "confusion_matrix_json": canonical_json(
                _confusion_matrix_list(_field(metrics, "confusion_matrix"))
            ),
        }
        row.update({key: float(_field(metrics, key)) for key in METRIC_KEYS})
        row.update({key: float(_field(timings, key)) for key in TIMING_KEYS})
        rows.append(row)
    frame = pd.DataFrame(rows, columns=list(TEST_RESULT_COLUMNS))
    frame["k"] = frame["k"].astype("Int64")
    return frame


def _predictions_frame(final_results: Sequence[FinalResult], split: DatasetSplit) -> pd.DataFrame:
    sample_ids = split.test["sample_id"].tolist()
    y_true = [int(v) for v in split.test["label"].tolist()]
    parts: list[pd.DataFrame] = []
    for spec, evaluation in final_results:
        y_pred = [int(v) for v in _field(evaluation, "predictions")]
        if len(y_pred) != len(y_true):
            raise ValueError(
                f"{spec.candidate_id}: {len(y_pred)} predictions for {len(y_true)} test samples"
            )
        parts.append(pd.DataFrame({
            "candidate_id": spec.candidate_id, "sample_id": sample_ids,
            "y_true": y_true, "y_pred": y_pred,
        }))
    return pd.concat(parts, ignore_index=True)[list(PREDICTION_COLUMNS)]


def save_results(
    run_dir: Path,
    config: Config,
    manifest: dict[str, Any],
    split: DatasetSplit,
    cv_results: pd.DataFrame | None,
    selections: list[ExperimentSpec],
    final_results: list[tuple[ExperimentSpec, FinalEvaluation]],
) -> None:
    """Write the artifacts that belong to ``manifest["phase"]``.

    ``cv``: ``config.json``, ``manifest.json``, ``cv_results.csv`` and, when there
    are selections, ``selection.json``. ``final``: ``config.json``,
    ``manifest.json``, ``test_results.csv``, ``predictions.csv`` and, if
    ``output.save_models`` is true, one ``.joblib`` per selected pipeline.
    SMS text is never written.

    Args:
        run_dir: Run directory (created if missing).
        config: The validated config snapshot.
        manifest: Run manifest; must contain ``phase`` and ``run_id``.
        split: Split used for the run (sample ids/labels for predictions).
        cv_results: CV table; required for phase ``cv``, ignored otherwise.
        selections: Winning specs (phase ``cv``).
        final_results: ``(spec, FinalEvaluation)`` pairs (phase ``final``).

    Raises:
        FileExistsError: If any target file already exists (runs are immutable).
        ValueError: If the phase is unknown or required inputs for it are missing.
    """
    phase = manifest.get("phase")
    run_id = manifest.get("run_id")
    if phase not in PHASES or not isinstance(run_id, str):
        raise ValueError("manifest must contain a valid 'phase' and 'run_id'")
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_text_exclusive(run_dir / "config.json", pretty_json(config))
    _write_text_exclusive(run_dir / "manifest.json", pretty_json(manifest))

    if phase == "cv":
        if cv_results is None:
            raise ValueError("Phase 'cv' requires cv_results")
        _write_text_exclusive(run_dir / "cv_results.csv", _frame_to_csv(cv_results))
        if selections:
            selection = {
                "schema_version": SCHEMA_VERSION,
                "source_cv_run_id": run_id,
                "prepared_data_sha256": split.manifest["prepared_data_sha256"],
                "config_sha256": config_sha256(config),
                "selected": [_spec_to_dict(spec) for spec in selections],
            }
            _write_text_exclusive(run_dir / "selection.json", pretty_json(selection))
        return

    if not final_results:
        raise ValueError("Phase 'final' requires at least one result")
    _write_text_exclusive(
        run_dir / "test_results.csv", _frame_to_csv(_test_results_frame(final_results, split))
    )
    _write_text_exclusive(
        run_dir / "predictions.csv", _frame_to_csv(_predictions_frame(final_results, split))
    )
    if config["output"]["save_models"]:
        models_dir = _resolve_inside_root(
            find_project_root(run_dir), config["output"]["models_dir"], "output.models_dir"
        )
        target = models_dir / run_id
        target.mkdir(parents=True, exist_ok=False)
        for spec, evaluation in final_results:
            joblib.dump(_field(evaluation, "fitted_pipeline"), target / f"{spec.candidate_id}.joblib")


# ==========================================
# Split handling
# ==========================================


def _verify_split(split: DatasetSplit, config: Mapping[str, Any], raw_path: Path) -> None:
    """Ensure a saved split matches the config and raw file; never regenerate silently."""
    manifest = split.manifest
    protocol = config["protocol"]
    expected = {"seed": protocol["seed"], "test_size": protocol["test_size"],
                "cv_folds_count": protocol["cv_folds"]}
    for key, wanted in expected.items():
        if key not in manifest:
            raise SplitMismatchError(f"Saved split manifest lacks '{key}'")
        if manifest[key] != wanted:
            raise SplitMismatchError(
                f"Saved split has {key}={manifest[key]!r} but config requires {wanted!r}; "
                "create a new processed_dir and rerun every branch"
            )
    if raw_path.is_file():
        actual = sha256_file(raw_path)
        if manifest.get("raw_file_sha256") != actual:
            raise SplitMismatchError(
                "Raw data file changed since the split was created (sha256 mismatch); "
                "create a new processed_dir and rerun every branch"
            )
    else:
        _log_event(logging.WARNING, "raw_file_missing_skip_hash_check", raw_path=str(raw_path))


def _obtain_split(
    root: Path, config: Mapping[str, Any], *, create: bool
) -> tuple[DatasetSplit, JsonObject | None]:
    """Load the saved split, or (phase cv only) build and save it.

    Returns:
        ``(split, audit)``; when the split is loaded, ``audit`` comes from an
        optional ``audit.json`` beside it (else ``None``).
    """
    processed_dir = _resolve_inside_root(root, config["dataset"]["processed_dir"], "dataset.processed_dir")
    raw_path = _resolve_inside_root(root, config["dataset"]["raw_path"], "dataset.raw_path")
    if (processed_dir / SPLIT_FILE_NAME).is_file():
        split = load_split(processed_dir)
        _verify_split(split, config, raw_path)
        _log_event(logging.INFO, "split_loaded", directory=str(processed_dir))
        return split, _read_optional_audit(processed_dir)
    if not create:
        raise FileNotFoundError(
            f"No saved split in {processed_dir}; run phase 'cv' before 'final'"
        )
    prepared = prepare_data(load_data(raw_path))
    split = make_split(prepared, config)
    save_split(split, processed_dir)
    _log_event(logging.INFO, "split_created", directory=str(processed_dir),
               n_train=len(split.train), n_test=len(split.test))
    return split, _to_jsonable(_audit_as_mapping(prepared.audit))


def _read_optional_audit(processed_dir: Path) -> JsonObject | None:
    """Best-effort read of ``audit.json`` shipped next to a saved split.

    The audit is produced only while preparing raw data, so a split loaded from
    disk would otherwise lose it in the manifest. Absence or corruption is
    non-fatal: it is provenance metadata, not an input to any computation.
    """
    audit_path = processed_dir / "audit.json"
    if not audit_path.is_file():
        return None
    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        return _to_jsonable(payload) if isinstance(payload, Mapping) else None
    except (OSError, ValueError) as exc:
        _log_event(logging.WARNING, "audit_unreadable", path=str(audit_path), error=str(exc))
        return None


def _audit_as_mapping(audit: Any) -> Mapping[str, Any]:
    if isinstance(audit, Mapping):
        return audit
    if hasattr(audit, "__dataclass_fields__"):
        return {name: getattr(audit, name) for name in audit.__dataclass_fields__}
    raise ValueError(f"Unsupported audit type {type(audit).__name__}")


# ==========================================
# Selection file loading (phase final)
# ==========================================


@dataclass(frozen=True)
class LoadedSelection:
    """A verified ``selection.json``.

    Attributes:
        source_cv_run_id: Run id of the CV run that produced it.
        specs: Selected candidates, re-validated against the current config.
        sha256: Digest of the file bytes, for provenance.
    """

    source_cv_run_id: str
    specs: list[ExperimentSpec]
    sha256: str


def _load_selection(
    path: Path, config: Mapping[str, Any], split: DatasetSplit
) -> LoadedSelection:
    if not path.is_file():
        raise FileNotFoundError(f"Selection file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"),
                             object_pairs_hook=_reject_duplicate_keys,
                             parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ConfigError) as exc:
        raise SelectionError(f"Selection file {path} is not valid JSON: {exc}") from exc
    try:
        _check_keys(payload, "selection", SELECTION_KEYS)
    except ConfigError as exc:
        raise SelectionError(str(exc)) from exc
    if payload["schema_version"] != SCHEMA_VERSION:
        raise SelectionError(f"Unsupported selection schema_version {payload['schema_version']!r}")
    if payload["config_sha256"] != config_sha256(config):
        raise SelectionError(
            "Config changed since the CV run (config_sha256 mismatch); rerun phase 'cv'"
        )
    if payload["prepared_data_sha256"] != split.manifest.get("prepared_data_sha256"):
        raise SelectionError("Dataset fingerprint differs from the CV run; rerun phase 'cv'")
    run_id = payload["source_cv_run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise SelectionError("selection.source_cv_run_id must be a non-empty string")
    selected = payload["selected"]
    if not isinstance(selected, list) or not selected:
        raise SelectionError("selection.selected must be a non-empty list")

    expected = {spec.candidate_id: _spec_to_dict(spec) for spec in expand_experiments(config)}
    specs: list[ExperimentSpec] = []
    pairs: set[tuple[str, str]] = set()
    for item in selected:
        spec = _spec_from_dict(item)
        if expected.get(spec.candidate_id) != _spec_to_dict(spec):
            raise SelectionError(
                f"Selected candidate {spec.candidate_id} does not exist in the current config"
            )
        pair = (spec.branch, spec.classifier)
        if pair in pairs:
            raise SelectionError(f"More than one selected candidate for {pair}")
        pairs.add(pair)
        specs.append(spec)
    return LoadedSelection(run_id, specs, sha256_file(path))


def _resolve_selection_path(root: Path, selection_path: str | os.PathLike[str]) -> Path:
    candidate = Path(selection_path)
    if candidate.is_absolute() or candidate.is_file():
        return candidate.resolve()
    return (root / candidate).resolve()


# ==========================================
# Phase runners
# ==========================================


_BULKY_SPLIT_KEYS: Final[frozenset[str]] = frozenset({"train_ids", "test_ids", "cv_folds"})


def _split_manifest_summary(split: DatasetSplit) -> JsonObject:
    """Return the split manifest without per-sample lists.

    ``train_ids``/``test_ids``/``cv_folds`` can hold tens of thousands of values;
    they already live in ``split.json`` and are pinned by ``prepared_data_sha256``,
    so repeating them in every run manifest only bloats it.
    """
    summary = {k: v for k, v in split.manifest.items() if k not in _BULKY_SPLIT_KEYS}
    summary["n_train"] = len(split.train)
    summary["n_test"] = len(split.test)
    summary["n_cv_folds"] = len(split.cv_folds)
    return _to_jsonable(summary)


def _base_manifest(
    *, run_id: str, phase: str, config: Mapping[str, Any], split: DatasetSplit,
    audit: JsonObject | None, specs: Sequence[ExperimentSpec],
) -> JsonObject:
    return {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "phase": phase,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": _to_jsonable(config), "config_sha256": config_sha256(config),
        "split_manifest": _split_manifest_summary(split), "data_audit": audit,
        "package_versions": _package_versions(),
        "resolved_parameters": _resolved_parameters(specs, config),
        "environment": _environment(config), "timing_protocol": _timing_protocol(config),
    }


def _run_cv(root: Path, config: JsonObject) -> Path:
    paths_metrics = _resolve_inside_root(root, config["output"]["metrics_dir"], "output.metrics_dir")
    split, audit = _obtain_split(root, config, create=True)
    specs, excluded = expand_experiments_with_decisions(config)
    _log_event(logging.INFO, "cv_started", candidates=len(specs), folds=len(split.cv_folds))
    cv_results = cross_validate(specs, split.train, split.cv_folds, config)

    run_id = _new_run_id()
    run_dir = paths_metrics / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # exclusive: runs are immutable

    invalid = cv_results[cv_results["status"] == "invalid"]
    manifest = _base_manifest(run_id=run_id, phase="cv", config=config, split=split,
                              audit=audit, specs=specs)
    manifest.update({
        "candidate_counts": {"total": len(cv_results), "ok": int((cv_results["status"] == "ok").sum()),
                             "invalid": len(invalid)},
        "invalid_candidates": [{"candidate_id": r["candidate_id"], "reason": r["error"]}
                               for r in invalid.to_dict("records")],
        "excluded_combinations": excluded,
        "convergence_warnings": cv_results.attrs.get("convergence_warnings", []),
    })
    try:
        selections = select_best(cv_results)
    except NoValidCandidateError as exc:
        # Keep the expensive CV table for diagnosis, but emit no selection.json
        # so the final phase cannot be started from a failed search.
        manifest["failure"] = str(exc)
        save_results(run_dir, config, manifest, split, cv_results, [], [])
        _log_event(logging.ERROR, "cv_failed", run_dir=str(run_dir), error=str(exc))
        raise
    save_results(run_dir, config, manifest, split, cv_results, selections, [])
    _log_event(logging.INFO, "cv_finished", run_dir=str(run_dir), selected=len(selections))
    return run_dir


def _run_final(root: Path, config: JsonObject, selection_path: str | os.PathLike[str]) -> Path:
    paths_metrics = _resolve_inside_root(root, config["output"]["metrics_dir"], "output.metrics_dir")
    split, audit = _obtain_split(root, config, create=False)
    resolved_selection = _resolve_selection_path(root, selection_path)
    selection = _load_selection(resolved_selection, config, split)

    repeats = int(config["output"]["prediction_repeats"])
    results: list[FinalResult] = []
    diagnostics: dict[str, JsonObject] = {}
    for spec in selection.specs:
        _log_event(logging.INFO, "final_evaluation_started", candidate_id=spec.candidate_id)
        evaluation = evaluate_final(build_pipeline(spec, config), split, prediction_repeats=repeats)
        results.append((spec, evaluation))
        diagnostics[spec.candidate_id] = _fitted_diagnostics(_field(evaluation, "fitted_pipeline"))

    run_id = _new_run_id()
    run_dir = paths_metrics / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        source_path = resolved_selection.relative_to(root).as_posix()
    except ValueError:
        source_path = resolved_selection.as_posix()
    manifest = _base_manifest(run_id=run_id, phase="final", config=config, split=split,
                              audit=audit, specs=selection.specs)
    manifest.update({
        "candidate_counts": {"selected": len(selection.specs)},
        "source_selection_path": source_path, "source_cv_run_id": selection.source_cv_run_id,
        "source_selection": {"path": source_path, "sha256": selection.sha256,
                             "source_cv_run_id": selection.source_cv_run_id},
        "fitted_diagnostics": diagnostics,
    })
    save_results(run_dir, config, manifest, split, None, [], results)
    _log_event(logging.INFO, "final_finished", run_dir=str(run_dir), evaluated=len(results))
    return run_dir


def run(config_path: Path, phase: Phase, selection_path: Path | None = None) -> Path:
    """Run one phase of the experiment protocol.

    Args:
        config_path: Path to a JSON config (kept identical between phases).
        phase: ``"cv"`` (search on the training set) or ``"final"`` (test evaluation
            of an existing selection).
        selection_path: ``selection.json`` from a CV run; required for ``final``
            and forbidden for ``cv``.

    Returns:
        Path of the newly created run directory.

    Raises:
        ValueError: On an unknown phase or a wrong ``selection_path`` usage
            (includes :class:`ConfigError`, :class:`SelectionError`,
            :class:`NoValidCandidateError`, :class:`SplitMismatchError`).
        FileNotFoundError: If the config, raw data, split or selection is missing.
        FileExistsError: If an artifact would overwrite an existing file.
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    config_file = Path(config_path)
    config = load_config(config_file)
    root = find_project_root(config_file.resolve().parent)
    if phase == "cv":
        if selection_path is not None:
            raise ValueError("--selection is only valid with phase 'final'")
        return _run_cv(root, config)
    if selection_path is None:
        raise ValueError("phase 'final' requires a selection path")
    return _run_final(root, config, selection_path)


# ==========================================
# Command-line interface
# ==========================================


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sms_spam.experiments",
        description="Run the SMS spam feature-reduction experiments.",
    )
    parser.add_argument("--config", required=True, type=Path,
                        help="Path to the JSON config (e.g. configs/main.json).")
    parser.add_argument("--phase", required=True, choices=PHASES,
                        help="'cv' searches on the train set; 'final' evaluates a selection on test.")
    parser.add_argument("--selection", type=Path, default=None,
                        help="selection.json from a CV run (required for --phase final).")
    parser.add_argument("--log-level", default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; prints the new run directory on success.

    Args:
        argv: Argument vector (defaults to ``sys.argv[1:]``).

    Raises:
        SystemExit: Via ``parser.error`` for usage mistakes (exit 2); with code 2
            for config/data/selection errors and 1 when an artifact would be
            overwritten. Unexpected exceptions are intentionally not caught so
            their traceback reaches the user.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.phase == "final" and args.selection is None:
        parser.error("--phase final requires --selection from a completed CV run")
    if args.phase == "cv" and args.selection is not None:
        parser.error("--selection is only used with --phase final")
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        run_dir = run(args.config, args.phase, args.selection)
    except FileExistsError as exc:
        logger.error("Refusing to overwrite existing artifact: %s", exc)
        raise SystemExit(1) from exc
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        raise SystemExit(2) from exc
    print(run_dir)


if __name__ == "__main__":
    main()
