"""Owner: member 1. Stateless text cleaning; no corpus-level learning."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from .contracts import Config

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def clean_text(text: str, *, lowercase: bool = True) -> str:
    """Apply NFC, optional lowercase and whitespace normalization."""
    raise NotImplementedError("Member 1: implement clean_text")


def clean_texts(texts: Sequence[str], *, lowercase: bool = True) -> list[str]:
    """Clean texts without changing row count or order."""
    raise NotImplementedError("Member 1: implement clean_texts")


def build_preprocessor(config: Config) -> BaseEstimator:
    """Return an unfitted sklearn-compatible transformer; config is one section."""
    raise NotImplementedError("Member 1: implement build_preprocessor")
