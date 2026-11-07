"""Owner: member 1. Read, validate, deduplicate and share dataset splits."""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .contracts import Config, DatasetSplit, PreparedData

if TYPE_CHECKING:
    from pandas import DataFrame


def _canonicalize_text(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFC", text).casefold(),
    ).strip()


def _valid_labels(labels: pd.Series) -> bool:
    return all(
        isinstance(label, Integral) and not isinstance(label, bool) and label in (0, 1)
        for label in labels
    )


def load_data(path: Path) -> DataFrame:
    """Read UCI label<TAB>text into sample_id/text/label; validate rows."""
    if not path.is_file():
        raise FileNotFoundError(path)

    records: list[dict[str, str | int]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if "\t" not in line:
                raise ValueError(
                    f"line {line_number}: expected label<TAB>text"
                )

            raw_label, text = line.split("\t", 1)
            if raw_label not in {"ham", "spam"}:
                raise ValueError(
                    f"line {line_number}: invalid label {raw_label!r}"
                )
            if not text.strip():
                raise ValueError(f"line {line_number}: text is empty")

            canonical_text = _canonicalize_text(text)
            sample_id = hashlib.sha256(
                canonical_text.encode("utf-8")
            ).hexdigest()
            records.append(
                {
                    "sample_id": sample_id,
                    "text": text,
                    "label": 1 if raw_label == "spam" else 0,
                }
            )

    return pd.DataFrame(
        records, columns=["sample_id", "text", "label"]
    ).astype({"sample_id": "string", "text": "string", "label": "int64"})


def prepare_data(frame: DataFrame) -> PreparedData:
    """Deduplicate by canonical text; reject conflicting labels; return audit."""
    expected_columns = ["sample_id", "text", "label"]
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"expected columns {expected_columns}, got {list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("dataset must not be empty")
    if frame["sample_id"].isna().any() or frame["text"].isna().any():
        raise ValueError("sample_id and text must not contain missing values")
    if not frame["text"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("text values must be strings")
    if not _valid_labels(frame["label"]):
        raise ValueError("label values must be integers 0 or 1")

    working = frame.copy().reset_index(drop=True)
    working["_canonical_text"] = working["text"].map(_canonicalize_text)
    if working["_canonical_text"].eq("").any():
        raise ValueError("text must not be empty after canonicalization")

    label_counts = working.groupby("_canonical_text", sort=False)["label"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index.tolist()
    if conflicting_keys:
        raise ValueError(
            "conflicting labels for canonical text keys: "
            + ", ".join(repr(key) for key in conflicting_keys[:3])
        )

    duplicate_mask = working.duplicated("_canonical_text", keep="first")
    cleaned = working.loc[~duplicate_mask, expected_columns].reset_index(drop=True)
    audit = {
        "raw_rows": int(len(working)),
        "duplicate_rows_removed": int(duplicate_mask.sum()),
        "prepared_rows": int(len(cleaned)),
        "ham_rows": int((cleaned["label"] == 0).sum()),
        "spam_rows": int((cleaned["label"] == 1).sum()),
        "dedup_policy": (
            "nfc_casefold_collapse_whitespace_strip_keep_first_"
            "error_on_conflict"
        ),
    }
    return PreparedData(frame=cleaned, audit=audit)


def make_split(prepared: PreparedData, config: Config) -> DatasetSplit:
    """Make shared stratified holdout and CV positions on training data only."""
    frame = prepared.frame
    expected_columns = ["sample_id", "text", "label"]
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"expected columns {expected_columns}, got {list(frame.columns)}"
        )
    if frame.empty or frame["sample_id"].duplicated().any():
        raise ValueError("prepared data must be non-empty with unique sample_id")
    if not _valid_labels(frame["label"]):
        raise ValueError("label values must be integers 0 or 1")

    try:
        protocol = config["protocol"]
        seed = int(protocol["seed"])
        test_size = float(protocol["test_size"])
        cv_folds_count = int(protocol["cv_folds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "config.protocol must contain seed, test_size, and cv_folds"
        ) from exc
    if not 0 < test_size < 1:
        raise ValueError("protocol.test_size must be between 0 and 1")
    if cv_folds_count < 2:
        raise ValueError("protocol.cv_folds must be at least 2")
    if frame["label"].nunique() != 2:
        raise ValueError("prepared data must contain both labels")

    labels = frame["label"].to_numpy()
    holdout = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=seed
    )
    try:
        train_indices, test_indices = next(
            holdout.split(frame, labels)
        )
    except ValueError as exc:
        raise ValueError(f"cannot create stratified holdout: {exc}") from exc

    train = frame.iloc[train_indices].reset_index(drop=True)
    test = frame.iloc[test_indices].reset_index(drop=True)
    if train["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("train and test must both contain both labels")

    if train["label"].value_counts().min() < cv_folds_count:
        raise ValueError(
            "each training label must have at least cv_folds samples"
        )
    splitter = StratifiedKFold(
        n_splits=cv_folds_count, shuffle=True, random_state=seed
    )
    cv_folds: list[tuple[list[int], list[int]]] = []
    try:
        for fold_train, fold_validation in splitter.split(train, train["label"]):
            cv_folds.append(
                (fold_train.tolist(), fold_validation.tolist())
            )
    except ValueError as exc:
        raise ValueError(f"cannot create stratified CV folds: {exc}") from exc

    records = (
        frame[expected_columns]
        .sort_values("sample_id")
        .values.tolist()
    )
    prepared_hash = hashlib.sha256(
        json.dumps(
            records,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    raw_path = Path(config["dataset"]["raw_path"])
    if not raw_path.is_absolute():
        raw_path = Path(__file__).resolve().parents[2] / raw_path
    raw_file_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": config.get("schema_version", 1),
        "seed": seed,
        "test_size": test_size,
        "cv_folds_count": cv_folds_count,
        "raw_file_sha256": raw_file_sha256,
        "prepared_data_sha256": prepared_hash,
        "dedup_policy": prepared.audit.get("dedup_policy"),
        "train_ids": train["sample_id"].tolist(),
        "test_ids": test["sample_id"].tolist(),
        "cv_folds": [
            {
                "train_positions": fold_train,
                "validation_positions": fold_validation,
            }
            for fold_train, fold_validation in cv_folds
        ],
    }
    return DatasetSplit(
        train=train,
        test=test,
        cv_folds=cv_folds,
        manifest=manifest,
    )


def save_split(split: DatasetSplit, directory: Path) -> None:
    """Save train.csv, test.csv and split.json without overwriting old files."""
    expected_columns = ["sample_id", "text", "label"]
    for name, frame in (("train", split.train), ("test", split.test)):
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"{name} must have columns {expected_columns}, "
                f"got {list(frame.columns)}"
            )
        if frame["sample_id"].isna().any() or frame["text"].isna().any():
            raise ValueError(f"{name} contains missing sample_id or text")
        if not _valid_labels(frame["label"]):
            raise ValueError(f"{name} labels must be integers 0 or 1")
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate sample_id values")

    if set(split.train["sample_id"]) & set(split.test["sample_id"]):
        raise ValueError("train and test must not share sample_id values")
    if len(split.cv_folds) != len(split.manifest.get("cv_folds", [])):
        raise ValueError("cv_folds does not match manifest")

    manifest = dict(split.manifest)
    manifest["train_ids"] = split.train["sample_id"].tolist()
    manifest["test_ids"] = split.test["sample_id"].tolist()
    manifest["cv_folds"] = [
        {
            "train_positions": train_positions,
            "validation_positions": validation_positions,
        }
        for train_positions, validation_positions in split.cv_folds
    ]
    try:
        manifest_json = json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("manifest must contain only JSON-compatible values") from exc

    directory.mkdir(parents=True, exist_ok=True)
    targets = {
        "train": directory / "train.csv",
        "test": directory / "test.csv",
        "manifest": directory / "split.json",
    }
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing split files: "
            + ", ".join(existing)
        )

    split.train.to_csv(
        targets["train"], index=False, encoding="utf-8", lineterminator="\n"
    )
    split.test.to_csv(
        targets["test"], index=False, encoding="utf-8", lineterminator="\n"
    )
    targets["manifest"].write_text(manifest_json, encoding="utf-8")


def load_split(directory: Path) -> DatasetSplit:
    """Read the persisted split and verify schema, fingerprints and partitions."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)

    train_path = directory / "train.csv"
    test_path = directory / "test.csv"
    manifest_path = directory / "split.json"
    missing = [
        str(path)
        for path in (train_path, test_path, manifest_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing split files: " + ", ".join(missing))

    expected_columns = ["sample_id", "text", "label"]

    def read_frame(path: Path) -> DataFrame:
        try:
            frame = pd.read_csv(
                path,
                dtype={"sample_id": "string", "text": "string", "label": "int64"},
                keep_default_na=False,
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read {path}: {exc}") from exc
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"{path} must have columns {expected_columns}, "
                f"got {list(frame.columns)}"
            )
        if frame["sample_id"].isna().any() or frame["text"].isna().any():
            raise ValueError(f"{path} contains missing sample_id or text")
        if frame["text"].str.strip().eq("").any() or not bool(
            frame["label"].isin([0, 1]).all()
        ):
            raise ValueError(f"{path} contains invalid text or labels")
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"{path} contains duplicate sample_id values")
        expected_ids = frame["text"].map(
            lambda text: hashlib.sha256(
                _canonicalize_text(text).encode("utf-8")
            ).hexdigest()
        )
        if frame["sample_id"].tolist() != expected_ids.tolist():
            raise ValueError(f"{path} contains invalid sample_id values")
        return frame.reset_index(drop=True)

    train = read_frame(train_path)
    test = read_frame(test_path)
    if train.empty or test.empty:
        raise ValueError("train and test must not be empty")
    if train["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("train and test must both contain both labels")
    if set(train["sample_id"]) & set(test["sample_id"]):
        raise ValueError("train and test must not share sample_id values")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("split manifest must be a JSON object")
    try:
        json.dumps(manifest, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("split manifest must not contain NaN or Infinity") from exc

    required_manifest_keys = {
        "schema_version",
        "seed",
        "test_size",
        "cv_folds_count",
        "raw_file_sha256",
        "prepared_data_sha256",
        "dedup_policy",
        "train_ids",
        "test_ids",
        "cv_folds",
    }
    missing_keys = required_manifest_keys - manifest.keys()
    if missing_keys:
        raise ValueError(
            "manifest is missing keys: " + ", ".join(sorted(missing_keys))
        )
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("split manifest schema_version must be integer 1")
    if type(manifest["seed"]) is not int or not 0 <= manifest["seed"] < 2**32:
        raise ValueError("split manifest seed must be an integer in [0, 2**32)")
    if type(manifest["test_size"]) not in (int, float) or not 0 < manifest["test_size"] < 1:
        raise ValueError("split manifest test_size must be between 0 and 1")
    for key in ("raw_file_sha256", "prepared_data_sha256"):
        value = manifest[key]
        if key == "raw_file_sha256" and value is None:
            continue
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"split manifest {key} must be SHA-256 hex")
    if not isinstance(manifest["dedup_policy"], str) or not manifest["dedup_policy"].strip():
        raise ValueError("split manifest dedup_policy must be a non-empty string")
    if manifest["train_ids"] != train["sample_id"].tolist():
        raise ValueError("train.csv does not match manifest train_ids")
    if manifest["test_ids"] != test["sample_id"].tolist():
        raise ValueError("test.csv does not match manifest test_ids")

    combined = pd.concat([train, test], ignore_index=True)
    records = (
        combined[expected_columns]
        .sort_values("sample_id")
        .values.tolist()
    )
    prepared_hash = hashlib.sha256(
        json.dumps(
            records,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if manifest["prepared_data_sha256"] != prepared_hash:
        raise ValueError("prepared data fingerprint does not match manifest")

    cv_folds_count = manifest["cv_folds_count"]
    if (
        type(cv_folds_count) is not int
        or cv_folds_count < 2
        or not isinstance(manifest["cv_folds"], list)
        or len(manifest["cv_folds"]) != cv_folds_count
    ):
        raise ValueError("manifest cv_folds count is invalid")
    raw_folds = manifest["cv_folds"]
    cv_folds: list[tuple[list[int], list[int]]] = []
    validation_seen: list[int] = []
    train_size = len(train)
    for fold_number, fold in enumerate(raw_folds, start=1):
        if not isinstance(fold, dict):
            raise ValueError(f"CV fold {fold_number} must be an object")
        fold_train = fold.get("train_positions")
        fold_validation = fold.get("validation_positions")
        if not isinstance(fold_train, list) or not isinstance(
            fold_validation, list
        ):
            raise ValueError(f"CV fold {fold_number} positions must be lists")
        if any(type(position) is not int for position in fold_train + fold_validation):
            raise ValueError(f"CV fold {fold_number} positions must be integers")
        if any(
            position < 0 or position >= train_size
            for position in fold_train + fold_validation
        ):
            raise ValueError(f"CV fold {fold_number} contains out-of-range positions")
        if len(set(fold_train)) != len(fold_train) or len(
            set(fold_validation)
        ) != len(fold_validation):
            raise ValueError(f"CV fold {fold_number} contains duplicate positions")
        if set(fold_train) & set(fold_validation):
            raise ValueError(f"CV fold {fold_number} train/validation overlap")
        if set(fold_train) | set(fold_validation) != set(range(train_size)):
            raise ValueError(f"CV fold {fold_number} does not cover train data")
        if train.iloc[fold_train]["label"].nunique() != 2 or train.iloc[
            fold_validation
        ]["label"].nunique() != 2:
            raise ValueError(f"CV fold {fold_number} does not contain both labels")
        cv_folds.append((fold_train, fold_validation))
        validation_seen.extend(fold_validation)

    if sorted(validation_seen) != list(range(train_size)):
        raise ValueError("CV validation positions must cover train exactly once")

    return DatasetSplit(
        train=train,
        test=test,
        cv_folds=cv_folds,
        manifest=manifest,
    )
