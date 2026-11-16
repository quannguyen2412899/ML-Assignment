"""Behavioural tests for sms_spam.data (owner: member 1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from sms_spam.contracts import PreparedData
from sms_spam.data import load_data, load_split, make_split, prepare_data, save_split


def _write_raw(path: Path, n_ham: int = 30, n_spam: int = 20, extra: list[str] | None = None) -> Path:
    lines = [f"ham\tsee you at dinner number {i}" for i in range(n_ham)]
    lines += [f"spam\tWIN a free prize now, call 0800{i:04d}" for i in range(n_spam)]
    lines += extra or []
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _config(raw_path: Path, seed: int = 42, test_size: float = 0.2, folds: int = 3) -> dict[str, Any]:
    return {"schema_version": 1, "dataset": {"raw_path": str(raw_path)},
            "protocol": {"seed": seed, "test_size": test_size, "cv_folds": folds}}


@pytest.fixture()
def raw(tmp_path: Path) -> Path:
    return _write_raw(tmp_path / "SMSSpamCollection")


# ------------------------------------------------------------------ load_data

def test_load_data_parses_labels_and_hashes_canonical_text(raw: Path) -> None:
    frame = load_data(raw)
    assert list(frame.columns) == ["sample_id", "text", "label"]
    assert len(frame) == 50
    assert frame["label"].tolist() == [0] * 30 + [1] * 20
    first = frame.iloc[30]
    assert first["text"] == "WIN a free prize now, call 08000000"  # original text is kept
    expected = hashlib.sha256("win a free prize now, call 08000000".encode("utf-8")).hexdigest()
    assert first["sample_id"] == expected


def test_load_data_keeps_tabs_inside_text(tmp_path: Path) -> None:
    frame = load_data(_write_raw(tmp_path / "raw", 1, 1, extra=["ham\tleft\tright"]))
    assert frame.iloc[-1]["text"] == "left\tright"


@pytest.mark.parametrize("bad_line", ["ham no tab here", "maybe\tunknown label", "spam\t   "])
def test_load_data_rejects_malformed_lines(tmp_path: Path, bad_line: str) -> None:
    with pytest.raises(ValueError):
        load_data(_write_raw(tmp_path / "raw", 2, 2, extra=[bad_line]))


def test_load_data_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing")


# --------------------------------------------------------------- prepare_data

def test_prepare_data_removes_same_label_duplicates(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path / "raw", 3, 2, extra=["ham\tSEE you  at dinner number 0 ", "spam\twin a FREE prize now, call 08000001"])
    prepared = prepare_data(load_data(raw))
    assert len(prepared.frame) == 5
    assert prepared.frame["sample_id"].is_unique
    assert prepared.audit["raw_rows"] == 7
    assert prepared.audit["duplicate_rows_removed"] == 2
    assert (prepared.audit["ham_rows"], prepared.audit["spam_rows"]) == (3, 2)


def test_prepare_data_keeps_first_occurrence(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path / "raw", 1, 1, extra=["ham\tSee You At Dinner Number 0"])
    prepared = prepare_data(load_data(raw))
    assert "see you at dinner number 0" in prepared.frame["text"].tolist()


def test_prepare_data_rejects_conflicting_labels(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path / "raw", 2, 2, extra=["spam\tsee you at dinner number 1"])
    with pytest.raises(ValueError, match="conflicting"):
        prepare_data(load_data(raw))


def test_prepare_data_rejects_wrong_columns() -> None:
    with pytest.raises(ValueError):
        prepare_data(pd.DataFrame({"text": ["a"], "label": [0]}))


# ----------------------------------------------------------------- make_split

def test_split_is_disjoint_stratified_and_complete(raw: Path) -> None:
    prepared = prepare_data(load_data(raw))
    split = make_split(prepared, _config(raw))
    train_ids, test_ids = set(split.train["sample_id"]), set(split.test["sample_id"])
    assert not train_ids & test_ids
    assert train_ids | test_ids == set(prepared.frame["sample_id"])
    assert len(split.test) == 10
    assert split.test["label"].mean() == pytest.approx(prepared.frame["label"].mean())


def test_cv_folds_partition_train_and_keep_both_labels(raw: Path) -> None:
    split = make_split(prepare_data(load_data(raw)), _config(raw, folds=4))
    assert len(split.cv_folds) == 4
    seen: list[int] = []
    for fold_train, fold_validation in split.cv_folds:
        assert not set(fold_train) & set(fold_validation)
        assert set(fold_train) | set(fold_validation) == set(range(len(split.train)))
        assert split.train.iloc[fold_validation]["label"].nunique() == 2
        seen.extend(fold_validation)
    assert sorted(seen) == list(range(len(split.train)))


def test_split_is_reproducible_for_a_seed(raw: Path) -> None:
    prepared = prepare_data(load_data(raw))
    a, b = make_split(prepared, _config(raw)), make_split(prepared, _config(raw))
    c = make_split(prepared, _config(raw, seed=7))
    assert a.test["sample_id"].tolist() == b.test["sample_id"].tolist()
    assert a.cv_folds == b.cv_folds
    assert a.test["sample_id"].tolist() != c.test["sample_id"].tolist()


def test_split_manifest_records_fingerprints(raw: Path) -> None:
    split = make_split(prepare_data(load_data(raw)), _config(raw))
    assert split.manifest["raw_file_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert len(split.manifest["prepared_data_sha256"]) == 64
    assert split.manifest["seed"] == 42


@pytest.mark.parametrize("kwargs", [{"test_size": 0.0}, {"test_size": 1.0}, {"folds": 1}, {"folds": 30}])
def test_make_split_rejects_invalid_protocol(raw: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_split(prepare_data(load_data(raw)), _config(raw, **kwargs))


def test_make_split_needs_both_labels(tmp_path: Path) -> None:
    raw = _write_raw(tmp_path / "raw", 20, 0)
    with pytest.raises(ValueError):
        make_split(prepare_data(load_data(raw)), _config(raw))


# ---------------------------------------------------------- save / load split

def test_save_and_load_round_trip(raw: Path, tmp_path: Path) -> None:
    split = make_split(prepare_data(load_data(raw)), _config(raw))
    save_split(split, tmp_path / "split")
    loaded = load_split(tmp_path / "split")
    for name in ("train", "test"):
        pd.testing.assert_frame_equal(getattr(loaded, name), getattr(split, name), check_dtype=False)
    assert loaded.cv_folds == split.cv_folds
    assert loaded.manifest["prepared_data_sha256"] == split.manifest["prepared_data_sha256"]


def test_save_split_refuses_to_overwrite(raw: Path, tmp_path: Path) -> None:
    split = make_split(prepare_data(load_data(raw)), _config(raw))
    save_split(split, tmp_path / "split")
    with pytest.raises(FileExistsError):
        save_split(split, tmp_path / "split")


def test_save_split_rejects_overlapping_train_and_test(raw: Path, tmp_path: Path) -> None:
    split = make_split(prepare_data(load_data(raw)), _config(raw))
    split.test = pd.concat([split.test, split.train.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError):
        save_split(split, tmp_path / "split")


def _flip_one_label(directory: Path) -> None:
    frame = pd.read_csv(directory / "train.csv", keep_default_na=False)
    frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    frame.to_csv(directory / "train.csv", index=False, lineterminator="\n")


def _drop_one_row(directory: Path) -> None:
    frame = pd.read_csv(directory / "test.csv", keep_default_na=False)
    frame.iloc[1:].to_csv(directory / "test.csv", index=False, lineterminator="\n")


def _break_fold(directory: Path) -> None:
    manifest = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    manifest["cv_folds"][0]["validation_positions"].append(manifest["cv_folds"][0]["train_positions"][0])
    (directory / "split.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("tamper", [_flip_one_label, _drop_one_row, _break_fold])
def test_load_split_detects_tampering(raw: Path, tmp_path: Path, tamper: Any) -> None:
    save_split(make_split(prepare_data(load_data(raw)), _config(raw)), tmp_path / "split")
    tamper(tmp_path / "split")
    with pytest.raises(ValueError):
        load_split(tmp_path / "split")


def test_load_split_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nothing")


def test_prepared_data_type(raw: Path) -> None:
    assert isinstance(prepare_data(load_data(raw)), PreparedData)
