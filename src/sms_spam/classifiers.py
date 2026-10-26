"""Owner: member 3. Instantiate classifiers without training them."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
from .contracts import ClassifierName

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def build_classifier(name: ClassifierName, params: dict[str, Any], seed: int) -> BaseEstimator:
    """Return a fresh classifier from the contract.

    params is fixed_params merged with one candidate from grid; reject
    overlapping keys. For LinearSVC/SVC inject random_state=seed.
    Do not accept random_state in params or pass it to MultinomialNB.
    Explicit main.json settings must not be replaced by local defaults.
    """
    raise NotImplementedError("Member 3: implement build_classifier")
