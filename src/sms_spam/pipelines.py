"""Owner: member 3. Assemble shared builders; no fitting or file access."""
from __future__ import annotations

from typing import TYPE_CHECKING
from .contracts import Config, ExperimentSpec

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def build_pipeline(spec: ExperimentSpec, config: Config) -> Pipeline:
    """Return fresh preprocess/counts/tfidf/reduce/normalize/classifier steps.

    Reject svd + multinomial_nb and inconsistent branch/k combinations.
    """
    raise NotImplementedError("Member 3: implement build_pipeline using shared builders")
