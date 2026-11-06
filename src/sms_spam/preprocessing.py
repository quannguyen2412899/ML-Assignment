"""Owner: member 1. Stateless text cleaning; no corpus-level learning."""
from __future__ import annotations

from collections.abc import Sequence
import re
import unicodedata
from typing import TYPE_CHECKING

from sklearn.preprocessing import FunctionTransformer

from .contracts import Config

if TYPE_CHECKING:
    from sklearn.base import BaseEstimator


def _validate_config(config: Config) -> None:
    """Reject missing or unsupported options instead of filling defaults."""
    required = {"unicode_normalization", "lowercase", "collapse_whitespace", "strip"}
    if not isinstance(config, dict):
        raise ValueError("preprocessing config must be a dictionary")
    if set(config) != required:
        raise ValueError(
            "preprocessing config must contain exactly: " + ", ".join(sorted(required))
        )
    normalization = config["unicode_normalization"]
    if not isinstance(normalization, str) or normalization not in (
        "NFC", "NFD", "NFKC", "NFKD"
    ):
        raise ValueError("unicode_normalization must be NFC, NFD, NFKC, or NFKD")
    for key in ("lowercase", "collapse_whitespace", "strip"):
        if type(config[key]) is not bool:
            raise ValueError(f"preprocessing.{key} must be a boolean")


def clean_text(text: str, *, config: Config) -> str:
    """Use the preprocessing section: Unicode form, lowercase, whitespace, strip.

    No implicit options: build_preprocessor passes the validated config.
    No stemming, lemmatization, number or URL replacement in this design.
    """
    _validate_config(config)
    if not isinstance(text, str):
        raise ValueError("text must be a string")

    cleaned = unicodedata.normalize(config["unicode_normalization"], text)
    if config["lowercase"]:
        cleaned = cleaned.lower()
    if config["collapse_whitespace"]:
        cleaned = re.sub(r"\s+", " ", cleaned)
    if config["strip"]:
        cleaned = cleaned.strip()
    return cleaned


def clean_texts(texts: Sequence[str], *, config: Config) -> list[str]:
    """Clean texts without changing row count or order."""
    _validate_config(config)
    if isinstance(texts, (str, bytes)):
        raise ValueError("texts must be a sequence of strings, not a single string")
    try:
        iterator = iter(texts)
    except TypeError as exc:
        raise ValueError("texts must be a sequence of strings") from exc
    return [clean_text(text, config=config) for text in iterator]


def build_preprocessor(config: Config) -> BaseEstimator:
    """Return an unfitted transformer; config is config["preprocessing"].

    Forward config to clean_texts, e.g. as FunctionTransformer kw_args.
    """
    _validate_config(config)
    return FunctionTransformer(
        clean_texts,
        validate=False,
        kw_args={"config": dict(config)},
    )
