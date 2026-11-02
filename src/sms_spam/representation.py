"""Owner: member 1. Build CountVectorizer and TF-IDF; never fit here."""
from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from .contracts import Config, Step


def build_representation(config: Config) -> list[Step]:
    """Return unfitted counts/tfidf steps from the representation section.

    Forward explicit count/tfidf parameters; convert ngram_range to tuple.
    Do not override values in main.json with builder-local settings.
    """
    count_params = dict(config["count"])
    count_params["ngram_range"] = tuple(count_params["ngram_range"])

    tfidf_params = dict(config["tfidf"])
    return [
        ("counts", CountVectorizer(**count_params)),
        ("tfidf", TfidfTransformer(**tfidf_params)),
    ]
