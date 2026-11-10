"""Feature-reduction step builders for the three experimental branches.

This module owns the ``reduce`` and ``normalize`` steps of the shared sklearn
``Pipeline`` (``preprocess -> counts -> tfidf -> reduce -> normalize -> classifier``).

* ``baseline`` keeps the TF-IDF space unchanged (both steps are ``"passthrough"``).
* ``chi2``     selects the ``k`` best columns with ``SelectKBest(chi2)``.
* ``svd``      projects onto ``k`` components with ``TruncatedSVD`` and then
  L2-normalises every row.

Builders never read files, never fit, and return fresh unfitted objects. The
feasibility of ``k`` depends on the training-fold matrix, which only exists at
fit time, so it is enforced by the ``Bounded*`` estimators below and reported
through :class:`InvalidComponentCountError`. That single exception type is the
only failure the experiment runner is allowed to turn into ``status=invalid``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import Normalizer

from .contracts import Branch, Config, Step

__all__ = [
    "BRANCHES",
    "PASSTHROUGH",
    "BoundedSelectKBest",
    "BoundedTruncatedSVD",
    "InvalidComponentCountError",
    "ReductionSettings",
    "build_reduction",
    "parse_reduction_settings",
]

logger = logging.getLogger(__name__)

# ==========================================
# Constants
# ==========================================

BRANCHES: Final[tuple[str, ...]] = ("baseline", "chi2", "svd")
PASSTHROUGH: Final[str] = "passthrough"
REDUCE_STEP: Final[str] = "reduce"
NORMALIZE_STEP: Final[str] = "normalize"

_SUPPORTED_SCORE_FUNC: Final[str] = "chi2"
_SUPPORTED_SVD_ALGORITHM: Final[str] = "randomized"
_SUPPORTED_NORM: Final[str] = "l2"
_MAX_SEED: Final[int] = 2**32 - 1  # numpy RandomState upper bound


# ==========================================
# Errors
# ==========================================


class InvalidComponentCountError(ValueError):
    """Raised at fit time when ``k`` is infeasible for the given training matrix.

    Subclasses ``ValueError`` to honour the project contract (data/configuration
    errors are ``ValueError``) while remaining distinguishable: the runner records
    only this type as ``status=invalid`` and lets every other failure propagate.
    """


# ==========================================
# Configuration parsing
# ==========================================


@dataclass(frozen=True)
class ReductionSettings:
    """Validated view of ``config["reduction"]``.

    Attributes:
        chi2_score_func: Scoring function name for ``SelectKBest``.
        svd_algorithm: ``TruncatedSVD`` solver name.
        svd_n_iter: Number of randomized-SVD power iterations.
        normalizer_norm: Norm used by the post-SVD ``Normalizer``.
        normalizer_copy: Whether the ``Normalizer`` copies its input.
    """

    chi2_score_func: str
    svd_algorithm: str
    svd_n_iter: int
    normalizer_norm: str
    normalizer_copy: bool


def _require_section(
    parent: Mapping[str, Any], name: str, required: frozenset[str]
) -> Mapping[str, Any]:
    """Return ``parent[name]`` after checking it has exactly the ``required`` keys."""
    if name not in parent:
        raise ValueError(f"reduction config is missing section '{name}'")
    section = parent[name]
    if not isinstance(section, Mapping):
        raise ValueError(f"reduction.{name} must be an object, got {type(section).__name__}")
    missing = sorted(required - section.keys())
    unknown = sorted(set(section) - required)
    if missing:
        raise ValueError(f"reduction.{name} is missing required keys: {missing}")
    if unknown:
        raise ValueError(f"reduction.{name} has unsupported keys: {unknown}")
    return section


def parse_reduction_settings(config: Mapping[str, Any]) -> ReductionSettings:
    """Validate ``config["reduction"]`` and return typed settings.

    Missing keys are errors (no silent defaults), as are unsupported values:
    extending the supported choices requires a contract update first.

    Args:
        config: The ``reduction`` section of the experiment config.

    Returns:
        Immutable :class:`ReductionSettings`.

    Raises:
        ValueError: If ``config`` is not a mapping, a key is missing/unknown, or a
            value has the wrong type or is not a supported choice. ``k`` and
            ``random_state`` must not appear here; they come from the spec/protocol.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"reduction config must be an object, got {type(config).__name__}")
    expected_sections = {"chi2", "svd", "normalizer"}
    unknown_sections = sorted(set(config) - expected_sections)
    if unknown_sections:
        raise ValueError(f"reduction has unsupported sections: {unknown_sections}")

    chi2_cfg = _require_section(config, "chi2", frozenset({"score_func"}))
    svd_cfg = _require_section(config, "svd", frozenset({"algorithm", "n_iter"}))
    norm_cfg = _require_section(config, "normalizer", frozenset({"norm", "copy"}))

    if chi2_cfg["score_func"] != _SUPPORTED_SCORE_FUNC:
        raise ValueError(
            f"reduction.chi2.score_func must be '{_SUPPORTED_SCORE_FUNC}', "
            f"got {chi2_cfg['score_func']!r}"
        )
    if svd_cfg["algorithm"] != _SUPPORTED_SVD_ALGORITHM:
        raise ValueError(
            f"reduction.svd.algorithm must be '{_SUPPORTED_SVD_ALGORITHM}', "
            f"got {svd_cfg['algorithm']!r}"
        )
    n_iter = svd_cfg["n_iter"]
    # bool is an int subclass; reject it explicitly so `true` is not read as 1.
    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError(f"reduction.svd.n_iter must be an integer >= 1, got {n_iter!r}")
    if norm_cfg["norm"] != _SUPPORTED_NORM:
        raise ValueError(
            f"reduction.normalizer.norm must be '{_SUPPORTED_NORM}', got {norm_cfg['norm']!r}"
        )
    if not isinstance(norm_cfg["copy"], bool):
        raise ValueError(
            f"reduction.normalizer.copy must be a boolean, got {norm_cfg['copy']!r}"
        )

    return ReductionSettings(
        chi2_score_func=_SUPPORTED_SCORE_FUNC,
        svd_algorithm=_SUPPORTED_SVD_ALGORITHM,
        svd_n_iter=n_iter,
        normalizer_norm=_SUPPORTED_NORM,
        normalizer_copy=norm_cfg["copy"],
    )


# ==========================================
# Fit-time bounds enforcement
# ==========================================


def _matrix_shape(X: Any) -> tuple[int, int]:
    """Return ``(n_samples, n_features)`` of a 2-D dense or sparse matrix."""
    shape = getattr(X, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError("Expected a 2-D matrix with a 'shape' attribute")
    return int(shape[0]), int(shape[1])


def _check_k(k: Any, *, upper_exclusive: bool, n_samples: int, n_features: int, who: str) -> None:
    """Raise :class:`InvalidComponentCountError` unless ``k`` fits the matrix.

    Args:
        k: Requested dimensionality.
        upper_exclusive: If True require ``k < min(n_samples, n_features)``
            (conservative randomized-SVD bound from design.md); otherwise
            ``k <= n_features`` (chi2).
        n_samples: Rows of the training matrix.
        n_features: Columns of the training matrix.
        who: Estimator label used in the message.
    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise InvalidComponentCountError(f"{who}: k must be an integer, got {k!r}")
    if upper_exclusive:
        limit = min(n_samples, n_features)
        if not 1 <= k < limit:
            raise InvalidComponentCountError(
                f"{who}: k={k} outside [1, {limit - 1}] "
                f"(n_samples={n_samples}, n_features={n_features})"
            )
    elif not 1 <= k <= n_features:
        raise InvalidComponentCountError(
            f"{who}: k={k} outside [1, {n_features}] (n_features={n_features})"
        )


class BoundedSelectKBest(SelectKBest):
    """``SelectKBest`` that rejects infeasible ``k`` with a dedicated error.

    sklearn would raise a generic ``ValueError`` for ``k > n_features``; a
    dedicated subclass lets the runner distinguish "k does not fit this fold"
    from genuine programming errors. Must be a module-level class so fitted
    pipelines remain picklable.
    """

    def fit(self, X: Any, y: Any = None) -> BoundedSelectKBest:
        """Validate ``k`` against ``X`` and then fit like ``SelectKBest``.

        Args:
            X: Non-negative training matrix of shape ``(n_samples, n_features)``.
            y: Training labels.

        Returns:
            The fitted selector.

        Raises:
            InvalidComponentCountError: If ``k`` is not in ``[1, n_features]``.
            ValueError: If ``X`` is not 2-D.
        """
        n_samples, n_features = _matrix_shape(X)
        _check_k(
            self.k,
            upper_exclusive=False,
            n_samples=n_samples,
            n_features=n_features,
            who="SelectKBest(chi2)",
        )
        return super().fit(X, y)  # type: ignore[return-value]


class BoundedTruncatedSVD(TruncatedSVD):
    """``TruncatedSVD`` enforcing ``1 <= k < min(n_samples, n_features)``.

    The strict upper bound is deliberately more conservative than sklearn's own
    check so that a candidate is valid on *every* training fold or on none.
    """

    def fit(self, X: Any, y: Any = None) -> BoundedTruncatedSVD:
        """Fit the projection after validating ``n_components``.

        Args:
            X: Training matrix of shape ``(n_samples, n_features)``.
            y: Ignored; present for API compatibility.

        Returns:
            The fitted decomposition.

        Raises:
            InvalidComponentCountError: If ``n_components`` is infeasible.
        """
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        """Validate ``n_components`` then fit and project ``X``.

        Args:
            X: Training matrix of shape ``(n_samples, n_features)``.
            y: Ignored; present for API compatibility.

        Returns:
            Dense array of shape ``(n_samples, n_components)``.

        Raises:
            InvalidComponentCountError: If ``n_components`` is infeasible.
        """
        n_samples, n_features = _matrix_shape(X)
        _check_k(
            self.n_components,
            upper_exclusive=True,
            n_samples=n_samples,
            n_features=n_features,
            who="TruncatedSVD",
        )
        return super().fit_transform(X, y)


# ==========================================
# Public builder
# ==========================================


def _validate_branch_inputs(branch: str, k: int | None, seed: int) -> None:
    """Validate the cheap, fit-independent builder arguments."""
    if branch not in BRANCHES:
        raise ValueError(f"Unknown branch {branch!r}; expected one of {BRANCHES}")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be an integer in [0, {_MAX_SEED}], got {seed!r}")
    if branch == "baseline":
        if k is not None:
            raise ValueError(f"Branch 'baseline' does not take k, got k={k!r}")
        return
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Branch {branch!r} requires an integer k >= 1, got {k!r}")


def build_reduction(
    branch: Branch,
    k: int | None,
    seed: int,
    *,
    config: Config,
) -> list[Step]:
    """Build the ``reduce`` and ``normalize`` pipeline steps for a branch.

    Args:
        branch: One of ``"baseline"``, ``"chi2"``, ``"svd"``.
        k: Target dimensionality; must be ``None`` for ``baseline`` and a positive
            integer otherwise. Its feasibility is checked at fit time.
        seed: Value for ``TruncatedSVD.random_state`` (``protocol.seed``).
        config: The ``reduction`` section of the config (keyword-only).

    Returns:
        ``[("reduce", step), ("normalize", step)]`` of fresh, unfitted objects;
        a step is the string ``"passthrough"`` when the branch does not need it.

    Raises:
        ValueError: On an unknown branch, an invalid ``k``/``seed`` combination,
            or an invalid ``config`` section.

    Edge cases:
        * No normalisation follows chi2; TF-IDF rows are already L2-normalised and
          chi2 only drops columns.
        * ``Normalizer`` leaves zero vectors unchanged.
    """
    _validate_branch_inputs(branch, k, seed)
    settings = parse_reduction_settings(config)

    if branch == "baseline":
        return [(REDUCE_STEP, PASSTHROUGH), (NORMALIZE_STEP, PASSTHROUGH)]

    if branch == "chi2":
        selector = BoundedSelectKBest(score_func=chi2, k=k)
        return [(REDUCE_STEP, selector), (NORMALIZE_STEP, PASSTHROUGH)]

    svd = BoundedTruncatedSVD(
        n_components=k,
        algorithm=settings.svd_algorithm,
        n_iter=settings.svd_n_iter,
        random_state=seed,
    )
    normalizer = Normalizer(norm=settings.normalizer_norm, copy=settings.normalizer_copy)
    return [(REDUCE_STEP, svd), (NORMALIZE_STEP, normalizer)]
