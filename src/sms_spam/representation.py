"""Owner: member 1. Build CountVectorizer and TF-IDF; never fit here."""
from __future__ import annotations
from .contracts import Config, Step


def build_representation(config: Config) -> list[Step]:
    """Return unfitted steps named counts and tfidf from representation config."""
    raise NotImplementedError("Member 1: implement build_representation")
