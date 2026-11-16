"""Behavioural tests for sms_spam.preprocessing and sms_spam.representation (owner: member 1)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from sms_spam.preprocessing import build_preprocessor, clean_text, clean_texts
from sms_spam.representation import build_representation

PREP: dict[str, Any] = {"unicode_normalization": "NFC", "lowercase": True,
                        "collapse_whitespace": True, "strip": True}
REP: dict[str, Any] = {
    "count": {"analyzer": "word", "ngram_range": [1, 2], "lowercase": False, "strip_accents": None,
              "stop_words": None, "token_pattern": r"(?u)\b\w\w+\b", "min_df": 1, "max_df": 1.0,
              "max_features": None, "binary": False},
    "tfidf": {"use_idf": True, "smooth_idf": True, "sublinear_tf": False, "norm": "l2"},
}


# ----------------------------------------------------------------- clean_text

def test_clean_text_applies_all_enabled_steps() -> None:
    decomposed = "Café"  # 'e' + combining acute accent
    assert clean_text(f"  FREE\t\n{decomposed}   NOW  ", config=PREP) == "free café now"


def test_disabled_options_leave_text_unchanged() -> None:
    config = {"unicode_normalization": "NFC", "lowercase": False,
              "collapse_whitespace": False, "strip": False}
    assert clean_text("  Hi\t THERE  ", config=config) == "  Hi\t THERE  "


def test_clean_text_does_not_replace_numbers_or_urls() -> None:
    assert clean_text("Call 0800 123 or visit WWW.X.COM", config=PREP) == "call 0800 123 or visit www.x.com"


@pytest.mark.parametrize(
    "config",
    [
        {k: v for k, v in PREP.items() if k != "strip"},
        {**PREP, "stem": True},
        {**PREP, "unicode_normalization": "NFX"},
        {**PREP, "lowercase": 1},
        [("lowercase", True)],
    ],
)
def test_invalid_config_is_rejected(config: Any) -> None:
    with pytest.raises(ValueError):
        clean_text("text", config=config)


def test_clean_text_rejects_non_strings() -> None:
    with pytest.raises(ValueError):
        clean_text(None, config=PREP)  # type: ignore[arg-type]


def test_clean_texts_keeps_row_count_and_order() -> None:
    texts = ["B  b", " A", "c\n"]
    assert clean_texts(texts, config=PREP) == ["b b", "a", "c"]
    assert clean_texts([], config=PREP) == []


def test_clean_texts_rejects_a_single_string() -> None:
    with pytest.raises(ValueError):
        clean_texts("not a list", config=PREP)


def test_preprocessor_is_stateless_and_matches_clean_texts() -> None:
    preprocessor = build_preprocessor(PREP)
    texts = ["  HELLO   World ", "Ok"]
    assert list(preprocessor.fit_transform(texts)) == clean_texts(texts, config=PREP)
    other = build_preprocessor(PREP).fit(["completely", "different"])
    assert list(other.transform(texts)) == clean_texts(texts, config=PREP)


def test_preprocessor_does_not_share_config_object() -> None:
    config = dict(PREP)
    preprocessor = build_preprocessor(config)
    config["lowercase"] = False
    assert list(preprocessor.transform(["ABC"])) == ["abc"]


# ------------------------------------------------------------- representation

def test_representation_returns_unfitted_counts_then_tfidf() -> None:
    steps = build_representation(REP)
    assert [name for name, _ in steps] == ["counts", "tfidf"]
    counts, tfidf = steps[0][1], steps[1][1]
    assert isinstance(counts, CountVectorizer) and isinstance(tfidf, TfidfTransformer)
    assert counts.ngram_range == (1, 2)
    assert not hasattr(counts, "vocabulary_")


def test_representation_does_not_mutate_config() -> None:
    config = copy.deepcopy(REP)
    build_representation(config)
    assert config == REP


def test_vocabulary_comes_from_training_text_only() -> None:
    (_, counts), (_, tfidf) = build_representation(REP)
    train = ["free prize now", "see you later"]
    tfidf.fit(counts.fit_transform(train))
    matrix = tfidf.transform(counts.transform(["unseenword free"]))
    assert "unseenword" not in counts.vocabulary_
    assert matrix.shape[1] == len(counts.vocabulary_)


def test_tfidf_output_is_sparse_non_negative_and_l2_normalised() -> None:
    (_, counts), (_, tfidf) = build_representation(REP)
    matrix = tfidf.fit_transform(counts.fit_transform(["free prize now", "see you later", "free free call"]))
    assert sparse.issparse(matrix)
    assert matrix.min() >= 0
    assert np.allclose(sparse.linalg.norm(matrix, axis=1), 1.0)
