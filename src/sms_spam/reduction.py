"""Owner: member 2. Shared baseline, chi2 and SVD reduction builders."""
from __future__ import annotations
from .contracts import Branch, Config, Step


def build_reduction(
    branch: Branch, k: int | None, seed: int, *, config: Config
) -> list[Step]:
    """Return reduce/normalize steps; unused steps are passthrough.

    Baseline: both passthrough. Chi2: SelectKBest then passthrough.
    config is the reduction section from main.json. Read chi2.score_func,
    svd.algorithm/n_iter and normalizer.norm/copy from that section.
    Resolve score_func="chi2" to sklearn.feature_selection.chi2.
    SVD: n_components=k and random_state=seed; then Normalizer.
    Only SVD applies normalization; baseline/chi2 normalize is passthrough.
    Enforce matrix-dependent k at fit; never silently clip k.
    """
    raise NotImplementedError("Member 2: implement build_reduction")
