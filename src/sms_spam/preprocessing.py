"""Owner: member 1. Stateless text cleaning; no corpus-level learning."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from .contracts import Config

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def clean_text(text: str, *, config: Config) -> str:
    """Use the preprocessing section: Unicode form, lowercase, whitespace, strip.

    No implicit options: build_preprocessor passes the validated config.
    No stemming, lemmatization, number or URL replacement in this design.
    """
    raise NotImplementedError("Member 1: implement clean_text")


def clean_texts(texts: Sequence[str], *, config: Config) -> list[str]:
    """Clean texts without changing row count or order."""
    raise NotImplementedError("Member 1: implement clean_texts")


def build_preprocessor(config: Config) -> BaseEstimator:
    """Return an unfitted transformer; config is config["preprocessing"].

    Forward config to clean_texts, e.g. as FunctionTransformer kw_args.
    """
    raise NotImplementedError("Member 1: implement build_preprocessor")
