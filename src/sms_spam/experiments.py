"""Owner: member 2. Experiment orchestration; business functions are TODO."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TYPE_CHECKING
from .contracts import Config, DatasetSplit, ExperimentSpec, FinalEvaluation, Fold, Phase

if TYPE_CHECKING:
    from pandas import DataFrame


def load_config(path: Path) -> Config:
    """Load and validate schema v1. Resolve paths against the project root."""
    raise NotImplementedError("Member 2: implement load_config")


def expand_experiments(config: Config) -> list[ExperimentSpec]:
    """Expand stable candidate IDs and grids; additional experiments are opt-in."""
    raise NotImplementedError("Member 2: implement expand_experiments")


def cross_validate(
    specs: list[ExperimentSpec], train: DataFrame, folds: list[Fold], config: Config
) -> DataFrame:
    """Return candidate results. There is deliberately no test argument."""
    raise NotImplementedError("Member 2: implement cross_validate")


def select_best(cv_results: DataFrame) -> list[ExperimentSpec]:
    """Select per branch/classifier by mean F1, std F1, then candidate ID."""
    raise NotImplementedError("Member 2: implement select_best")


def save_results(
    run_dir: Path,
    config: Config,
    manifest: dict[str, Any],
    split: DatasetSplit,
    cv_results: DataFrame | None,
    selections: list[ExperimentSpec],
    final_results: list[tuple[ExperimentSpec, FinalEvaluation]],
) -> None:
    """Write phase-specific artifacts without overwriting previous run files.

    Split provides sample IDs and labels for prediction export in test order.
    See docs/contracts.md for mandatory schema and model-save rules.
    """
    raise NotImplementedError("Member 2: implement save_results")


def run(config_path: Path, phase: Phase, selection_path: Path | None = None) -> Path:
    """Coordinate cv or final phase and return its newly created run directory."""
    raise NotImplementedError("Member 2: implement run after shared modules are ready")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="SMS spam study scaffold: ML functions await implementation."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=["cv", "final"])
    parser.add_argument("--selection", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.phase == "final" and args.selection is None:
        parser.error("--phase final requires --selection from a completed CV run")
    if args.phase == "cv" and args.selection is not None:
        parser.error("--selection is only used with --phase final")
    run(args.config, args.phase, args.selection)


if __name__ == "__main__":
    main()
