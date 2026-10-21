"""Owner: member 3. Instantiate classifiers without training them."""
from __future__ import annotations

from typing import Any, TYPE_CHECKING
from .contracts import ClassifierName

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def build_classifier(name: ClassifierName, params: dict[str, Any], seed: int) -> BaseEstimator:
    """Return a fresh LinearSVC, MultinomialNB or RBF SVC from the contract."""
    raise NotImplementedError("Member 3: implement build_classifier")
