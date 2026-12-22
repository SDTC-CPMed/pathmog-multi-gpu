"""CPU tests for the Cox hyperparameter search."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from training.fold_train import build_config  # noqa: E402
from training.hparam_search import (  # noqa: E402
    FROZEN_GNN_WIDTHS,
    default_output_dir,
    main,
    parse_args,
    worse_seed_record,
)
from training.survival_hparam_search import (  # noqa: E402
    SURVIVAL_OBJECTIVE_NAME,
    apply_survival_trial_params,
    make_survival_holdout,
    run_survival_search,
    suggest_survival_trial_params,
    train_survival_holdout,
)


class _SurvivalTrial:
    def suggest_float(self, name, low, high, log=False):
        if name == "wd_over_lr":
            return 1.0
        return float(low)

    def suggest_categorical(self, name, choices):
        return choices[-1]


def _survival_config():
    return {
        "task": "survival",
        "endpoint": "PFI",
        "lr": 1e-4,
        "weight_decay": 0.0,
        "batch_size": 32,
        "model_params": {
            "pathway_embedding_dim": 8,
            "gnn_hidden_channels": 64,
            "pathway_out_channels": 128,
            "intra_attention_hidden_channels": 128,
            "inter_attention_hidden_channels": 128,
            "clinical_hidden_channels": 32,
            "final_hidden_channels": 64,
            "task": "survival",
        },
    }


def test_survival_trial_does_not_sample_a_class_weight():
    params = suggest_survival_trial_params(_SurvivalTrial(), max_batch_size=32)
    assert "pos_weight" not in params
    assert "pos_weight_mode" not in params
    assert params["weight_decay"] == pytest.approx(params["lr"])
    assert params["batch_size"] == 32


def test_survival_params_reject_weight_decay_above_learning_rate():
    params = {
        "lr": 1e-4,
        "weight_decay": 2e-4,
        "dropout": 0.2,
        "batch_size": 8,
    }
    with pytest.raises(ValueError, match="weight_decay"):
        apply_survival_trial_params(_survival_config(), params)


def test_survival_params_reject_a_classification_config():
    config = _survival_config()
    config["task"] = "classification"
    params = {
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "dropout": 0.2,
        "batch_size": 8,
    }
    with pytest.raises(ValueError, match="survival"):
        apply_survival_trial_params(config, params)


def test_survival_holdout_keeps_events_and_disjoint_patients():
    patient_ids = [f"TCGA-HC-{index:04d}" for index in range(40)]
    events = [1.0 if index % 4 == 0 else 0.0 for index in range(40)]
    train_ids, val_ids, test_ids = make_survival_holdout(
        patient_ids, events, val_size=0.25, seed=3
    )
    event_of = dict(zip(patient_ids, events))
    for split in (train_ids, val_ids, test_ids):
        observed = {int(event_of[str(patient_id)]) for patient_id in split}
        assert observed == {0, 1}
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(patient_ids)


def test_worse_seed_uses_the_lower_c_index_and_ranks_nan_last():
    records = [
        {"seed": 1, "val_c_index": 0.71},
        {"seed": 2, "val_c_index": float("nan")},
    ]
    worse = worse_seed_record(records, score_key="val_c_index")
    assert worse["seed"] == 2
    finite = worse_seed_record(
        [
            {"seed": 1, "val_c_index": 0.71},
            {"seed": 2, "val_c_index": 0.55},
        ],
        score_key="val_c_index",
    )
    assert finite["seed"] == 2


def test_survival_cli_defaults_and_rejects_crossed_flags(tmp_path):
    args = parse_args(["--task", "survival", "--endpoint", "PFI", "--dataset", "PRAD"])
    assert args.task == "survival"
    assert args.endpoint == "PFI"
    assert args.max_batch_size is None
    assert parse_args([]).task == "classification"

    pfi_dir = default_output_dir(
        "PRAD",
        package_root=tmp_path,
        task="survival",
        endpoint="PFI",
    )
    os_dir = default_output_dir("PRAD", package_root=tmp_path, task="survival", endpoint="OS")
    cls_dir = default_output_dir("PRAD", package_root=tmp_path)
    assert pfi_dir.name == "prad_pfi_hpo"
    assert os_dir.name == "prad_os_hpo"
    assert cls_dir.name == "prad_cls_hpo"
    assert len({pfi_dir, os_dir, cls_dir}) == 3

    with pytest.raises(ValueError, match="--endpoint"):
        main(["--endpoint", "PFI", "--skip-retrain", "--n-trials", "1"])
    with pytest.raises(ValueError, match="--cls-dirname"):
        main(
            [
                "--task",
                "survival",
                "--cls-dirname",
                "PRAD_cls",
                "--skip-retrain",
                "--n-trials",
                "1",
            ]
        )


def test_survival_search_reports_both_seeds_and_the_lower_test_score(tmp_path, monkeypatch):
    patient_ids = np.array([f"TCGA-HC-{index:04d}" for index in range(40)])
    survival = pd.DataFrame(
        {
            "PFI": [1.0 if index % 4 == 0 else 0.0 for index in range(40)],
            "PFI.time": [100.0 + index for index in range(40)],
            "OS": [0.0] * 40,
            "OS.time": [200.0] * 40,
        },
        index=patient_ids,
    )
    clinical = pd.DataFrame({"age": np.linspace(40, 70, 40)}, index=patient_ids)
    calls = {"n": 0}

    def fake_train(
        config,
        train_ids,
        val_ids,
        survival_df,
        clinical_df,
        device,
        verbosity=1,
        num_workers=0,
        run_dir=None,
        test_ids=None,
    ):
        calls["n"] += 1
        assert config["task"] == "survival"
        assert config["endpoint"] == "PFI"
        if test_ids is None:
            score = 0.81 if calls["n"] == 1 else 0.46
            return {"val_c_index": score, "val_auc": 0.6, "best_epoch": 1}
        val_score, test_score = (0.80, 0.52) if calls["n"] == 3 else (0.44, 0.77)
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "best_model.pt").write_bytes(b"weights")
        return {
            "val_c_index": val_score,
            "val_auc": 0.6,
            "test_c_index": test_score,
            "test_auc": 0.6,
            "best_epoch": 2,
        }

    def build_without_cohort_files(*args, **kwargs):
        kwargs.setdefault("num_pathways", 3)
        return build_config(*args, **kwargs)

    monkeypatch.setattr(
        "training.survival_hparam_search.build_config",
        build_without_cohort_files,
    )
    monkeypatch.setattr(
        "training.survival_hparam_search.load_aligned_patient_ids",
        lambda config: (patient_ids, survival, clinical),
    )
    monkeypatch.setattr(
        "training.survival_hparam_search.train_survival_holdout",
        fake_train,
    )
    payload = run_survival_search(
        "PRAD",
        tmp_path / "search",
        endpoint="PFI",
        n_trials=1,
        max_epochs=1,
        patience=1,
        retrain_epochs=1,
        retrain_patience=1,
        max_batch_size=4,
        seed=42,
        verbosity=0,
        device="cpu",
    )
    assert calls["n"] == 4
    assert payload["task"] == "survival"
    assert payload["endpoint"] == "PFI"
    assert payload["objective"] == SURVIVAL_OBJECTIVE_NAME
    assert payload["best_value"] == pytest.approx(0.46)
    assert [row["seed"] for row in payload["seed_runs"]] == [42, 43]
    retrain = payload["retrain"]
    assert retrain["min_val_c_index"] == pytest.approx(0.44)
    assert retrain["min_test_c_index"] == pytest.approx(0.52)
    assert retrain["worst_val_seed_test_c_index"] == pytest.approx(0.77)
    holdout = json.loads((tmp_path / "search" / "holdout_split.json").read_text())
    assert holdout["task"] == "survival"
    assert holdout["endpoint"] == "PFI"
    assert holdout["objective"] == "min_val_c_index"
    assert set(holdout["train_patient_ids"]).isdisjoint(holdout["test_patient_ids"])


def _pathway_graph(n_genes: int, pathway_idx: int) -> HeteroData:
    graph = HeteroData()
    graph["gene"].x = torch.randn(n_genes, 3)
    src = torch.arange(0, n_genes - 1)
    dst = src + 1
    graph["gene", "to", "gene"].edge_index = torch.stack([src, dst], dim=0)
    graph.pathway_idx = torch.tensor(pathway_idx)
    return graph


def test_survival_holdout_trains_on_cpu_with_clinical_features(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    patient_ids = [f"TCGA-HC-{index:04d}" for index in range(12)]
    for index, patient_id in enumerate(patient_ids):
        torch.save(
            {
                "patient_id": patient_id,
                "intra_pathway_graphs": [
                    _pathway_graph(3, 0),
                    _pathway_graph(4, 1),
                ],
                "clinical_features": torch.zeros(1, 1),
            },
            graph_dir / f"{patient_id}.pt",
        )
    survival = pd.DataFrame(
        {
            "PFI": [1.0 if index % 3 == 0 else 0.0 for index in range(12)],
            "PFI.time": [80.0 + 10.0 * index for index in range(12)],
        },
        index=patient_ids,
    )
    clinical = pd.DataFrame(
        {
            "age": [50.0 + index for index in range(12)],
            "zone": ["a" if index % 2 == 0 else "b" for index in range(12)],
        },
        index=patient_ids,
    )
    config = {
        "task": "survival",
        "endpoint": "PFI",
        "data_path": str(graph_dir),
        "lr": 1e-3,
        "weight_decay": 0.0,
        "batch_size": 4,
        "epochs": 1,
        "accumulation_steps": 1,
        "amp": "off",
        "early_stopping": {"patience": 1, "min_delta": 0.001},
        "model_params": {
            "num_pathways": 2,
            **FROZEN_GNN_WIDTHS,
            "dropout_rate": 0.1,
            "task": "survival",
        },
    }
    metrics = train_survival_holdout(
        config,
        patient_ids[:6],
        patient_ids[6:9],
        survival,
        clinical,
        torch.device("cpu"),
        verbosity=0,
        run_dir=tmp_path / "fit",
        test_ids=patient_ids[9:],
    )
    assert np.isfinite(metrics["val_c_index"])
    assert np.isfinite(metrics["test_c_index"])
    assert (tmp_path / "fit" / "best_model.pt").is_file()
