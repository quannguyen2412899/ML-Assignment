"""Owner: member 1. Read, validate, deduplicate and share dataset splits."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from .contracts import Config, DatasetSplit, PreparedData

if TYPE_CHECKING:
    from pandas import DataFrame


def load_data(path: Path) -> DataFrame:
    """Read UCI label<TAB>text into sample_id/text/label; validate rows."""
    raise NotImplementedError("Member 1: implement load_data; see docs/contracts.md")


def prepare_data(frame: DataFrame) -> PreparedData:
    """Deduplicate by canonical text; reject conflicting labels; return audit."""
    raise NotImplementedError("Member 1: implement prepare_data")


def make_split(prepared: PreparedData, config: Config) -> DatasetSplit:
    """Make shared stratified holdout and CV positions on training data only."""
    raise NotImplementedError("Member 1: implement make_split")


def save_split(split: DatasetSplit, directory: Path) -> None:
    """Save train.csv, test.csv and split.json without overwriting old files."""
    raise NotImplementedError("Member 1: implement save_split")


def load_split(directory: Path) -> DatasetSplit:
    """Read the persisted split and verify schema, fingerprints and partitions."""
    raise NotImplementedError("Member 1: implement load_split")
