"""Unit tests for AMP / accumulation config and training helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from training.engine import _resolve_amp, train_one_epoch  # noqa: E402
from training.fold_train import build_config  # noqa: E402


def _stub_processed_brca(tmp_path: Path) -> Path:
    processed = tmp_path / "data" / "processed" / "BRCA"
    processed.mkdir(parents=True)
    (processed / "id_mappings.json").write_text(
        '{"pathway_id_to_idx": {"p1": 0, "p2": 1}}'
    )
    return tmp_path


def test_resolve_amp_off_on_cpu():
    enabled, dtype, use_scaler = _resolve_amp("off", torch.device("cpu"))
    assert enabled is False
    assert dtype is None
    assert use_scaler is False


def test_resolve_amp_bf16_disabled_on_cpu():
    enabled, dtype, use_scaler = _resolve_amp("bf16", torch.device("cpu"))
    assert enabled is False
    assert use_scaler is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_resolve_amp_bf16_on_cuda():
    enabled, dtype, use_scaler = _resolve_amp("bf16", torch.device("cuda"))
    assert enabled is True
    assert dtype == torch.bfloat16
    assert use_scaler is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_resolve_amp_fp16_on_cuda():
    enabled, dtype, use_scaler = _resolve_amp("fp16", torch.device("cuda"))
    assert enabled is True
    assert dtype == torch.float16
    assert use_scaler is True


def test_resolve_amp_invalid():
    with pytest.raises(ValueError, match="Unknown amp"):
        _resolve_amp("fp32", torch.device("cpu"))


def test_build_config_amp_and_accum(tmp_path):
    root = _stub_processed_brca(tmp_path)
    cfg = build_config(
        str(root),
        "BRCA",
        accumulation_steps=8,
        amp="bf16",
        output_suffix="unit",
    )
    assert cfg["accumulation_steps"] == 8
    assert cfg["amp"] == "bf16"
    assert cfg["batch_size"] == 32
    assert cfg["model_params"]["num_pathways"] == 2


def test_build_config_defaults(tmp_path):
    root = _stub_processed_brca(tmp_path)
    cfg = build_config(str(root), "BRCA", output_suffix="unit")
    assert cfg["accumulation_steps"] == 4
    assert cfg["amp"] == "off"


def test_build_config_rejects_bad_amp(tmp_path):
    root = _stub_processed_brca(tmp_path)
    with pytest.raises(ValueError, match="amp must be"):
        build_config(str(root), "BRCA", amp="nope")


def test_build_config_rejects_bad_accum(tmp_path):
    root = _stub_processed_brca(tmp_path)
    with pytest.raises(ValueError, match="accumulation_steps"):
        build_config(str(root), "BRCA", accumulation_steps=0)


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 1)

    def forward(self, graphs_batch, clinical_features):
        x = clinical_features.mean(dim=1, keepdim=True).expand(-1, 4)
        return self.fc(x)


class _GraphsProxy:
    def to(self, device):
        return self


class _FakeLoader:
    def __init__(self, batches):
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


def test_train_one_epoch_accum_cpu():
    torch.manual_seed(0)
    model = _TinyModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    batches = []
    for _ in range(4):
        n = 4
        batches.append(
            {
                "graphs_batch": _GraphsProxy(),
                "clinical_features": torch.randn(n, 3),
                "time": torch.tensor([3.0, 2.0, 1.5, 1.0]),
                "event": torch.tensor([1.0, 0.0, 1.0, 0.0]),
            }
        )

    loss = train_one_epoch(
        model,
        _FakeLoader(batches),
        opt,
        device,
        accumulation_steps=2,
        verbosity=0,
        amp="off",
    )
    assert isinstance(loss, float)
    assert loss >= 0.0
