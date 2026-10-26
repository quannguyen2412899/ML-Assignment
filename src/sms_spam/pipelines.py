"""Owner: member 3. Assemble shared builders; no fitting or file access."""
from __future__ import annotations

from typing import TYPE_CHECKING
from .contracts import Config, ExperimentSpec

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def build_pipeline(spec: ExperimentSpec, config: Config) -> Pipeline:
    """Return fresh preprocess/counts/tfidf/reduce/normalize/classifier steps.

    Forward config["preprocessing"] to build_preprocessor,
    config["representation"] to build_representation, and
    config["reduction"] to build_reduction(..., config=...).
    Get the shared seed from config["protocol"]["seed"].
    Reject svd + multinomial_nb and inconsistent branch/k combinations.
    """
    raise NotImplementedError("Member 3: implement build_pipeline using shared builders")
