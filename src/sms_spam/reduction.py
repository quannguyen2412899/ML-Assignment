"""Owner: member 2. Shared baseline, chi2 and SVD reduction builders."""
from __future__ import annotations
from .contracts import Branch, Step


def build_reduction(branch: Branch, k: int | None, seed: int) -> list[Step]:
    """Return reduce/normalize steps; unused steps are passthrough.

    Baseline: both passthrough. Chi2: SelectKBest then passthrough.
    SVD: TruncatedSVD then Normalizer. Enforce matrix-dependent k at fit.
    """
    raise NotImplementedError("Member 2: implement build_reduction")
