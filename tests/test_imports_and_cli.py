"""Import smoke tests and CLI flag presence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))


def test_import_training_modules():
    import training.engine  # noqa: F401
    import training.fold_train  # noqa: F401
    import training.train_multi_gpu  # noqa: F401
    import training.train  # noqa: F401


def test_import_explain_run():
    import interpretation.explain_run  # noqa: F401


def test_train_multi_gpu_cli_has_amp_and_accum(monkeypatch):
    from training import train_multi_gpu

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_multi_gpu",
            "--dataset",
            "BRCA",
            "--amp",
            "bf16",
            "--accumulation-steps",
            "8",
            "--output-suffix",
            "cli_test",
        ],
    )
    args = train_multi_gpu.parse_args()
    assert args.amp == "bf16"
    assert args.accumulation_steps == 8


def test_explain_run_requires_paths(monkeypatch):
    from interpretation import explain_run

    monkeypatch.setattr(sys, "argv", ["explain_run"])
    with pytest.raises(SystemExit):
        explain_run.main()
