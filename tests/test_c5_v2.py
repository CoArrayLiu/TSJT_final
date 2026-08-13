from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from tsjt_c5_v2.models.c5 import TSJTC5V2
from tsjt_c5_v2.models.temporal_bank import (
    DEFAULT_SCALES,
    MultiScaleTemporalTeacher,
)
from tsjt_c5_v2.protocol import PROTOCOL_REVISION, _validate_config
from tsjt_c5_v2.training import pretraining, stage3


ROOT = Path(__file__).resolve().parents[1]
SCALE_STEPS = {"30min": 3, "1h": 6, "3h": 18, "6h": 36, "12h": 72}


def _model() -> TSJTC5V2:
    return TSJTC5V2(forecast_minutes=60, dropout=0.0)


def test_horizon_router_and_decoder_shapes_and_exact_mixture() -> None:
    torch.manual_seed(2025)
    model = _model()
    x = torch.randn(2, 6, 3, 3)
    result = model(x, torch.eye(3), return_aux=True)
    assert isinstance(result, dict)
    assert result["temporal_alpha"].shape == (2, 3, 6, 5)
    assert result["temporal_horizon_query"].shape == (2, 3, 6, 64)
    assert result["temporal_horizon_scale_context"].shape == (2, 3, 6, 5, 32)
    assert result["temporal_scale_candidates"].shape == (2, 3, 6, 5, 1)
    assert result["temporal_horizon_time_attention"].shape == (2, 3, 6, 6)
    assert torch.allclose(
        result["temporal_alpha"].sum(dim=-1),
        torch.ones(2, 3, 6),
        atol=1e-6,
    )
    expected = (
        result["temporal_alpha"].unsqueeze(-1)
        * result["temporal_scale_candidates"]
    ).sum(dim=3).permute(0, 2, 1, 3)
    assert torch.allclose(result["baseline_prediction"], expected, atol=1e-6)
    assert torch.isfinite(result["prediction"]).all()


def test_router_and_scale_candidates_receive_forecast_gradient() -> None:
    torch.manual_seed(7)
    model = _model()
    result = model(
        torch.randn(1, 6, 2, 3), torch.eye(2), return_aux=True
    )
    result["prediction"].square().mean().backward()
    assert model.temporal_bank.horizon_queries.grad is not None
    assert model.temporal_bank.learned_scale_keys.grad is not None
    assert model.output_decoder.shared_mlp[-1].weight.grad is not None
    assert float(model.temporal_bank.learned_scale_keys.grad.norm()) > 0


def test_teacher_shared_specific_parts_and_shared_future_head() -> None:
    teacher = MultiScaleTemporalTeacher(layers=1, dropout=0.0)
    histories = {
        scale: torch.randn(1, steps, 2, 3)
        for scale, steps in SCALE_STEPS.items()
    }
    parts = teacher(histories, return_parts=True)
    assert set(parts) == {"tokens", "shared", "specific"}
    for group in parts.values():
        assert set(group) == set(DEFAULT_SCALES)
        for value in group.values():
            assert value.shape == (1, 2, 8, 128)
    heads = pretraining._TeacherFutureHeads(128)
    predictions = heads(parts["tokens"])
    assert all(value.shape == (1, 2, 6) for value in predictions.values())


def test_horizon_oracle_masks_indistinguishable_scales() -> None:
    equal = torch.ones(1, 2, 6, 5)
    distribution, mask, gap, entropy = pretraining._scale_oracle(
        equal, 0.1, 0.02, 0.9
    )
    assert distribution.shape == equal.shape
    assert not mask.any()
    assert torch.allclose(gap, torch.zeros_like(gap))
    assert torch.allclose(entropy, torch.ones_like(entropy), atol=1e-6)

    distinct = equal.clone()
    distinct[..., 0] = 0.05
    _, distinct_mask, distinct_gap, distinct_entropy = pretraining._scale_oracle(
        distinct, 0.1, 0.02, 0.9
    )
    assert distinct_mask.all()
    assert (distinct_gap > 0.02).all()
    assert (distinct_entropy < 0.9).all()


def test_stage2_uses_original_c5_spatial_semantics(tmp_path: Path) -> None:
    torch.manual_seed(2025)
    dataset = [
        (
            torch.randn(6, 2, 3),
            {
                scale: torch.randn(steps, 2, 3)
                for scale, steps in SCALE_STEPS.items()
            },
            torch.randn(6, 2, 1),
        )
    ]
    model = _model()
    teacher = MultiScaleTemporalTeacher(layers=1, dropout=0.0)
    heads = pretraining._TeacherFutureHeads(128)
    config = {
        "run": {"seed": 2025, "num_workers": 0},
        "pretraining": {
            "retrieval_epochs": 1,
            "batch_size": 1,
            "learning_rate": 0.001,
            "bank_learning_rate": 0.0001,
            "teacher_temperature": 0.1,
            "scale_temperature": 0.1,
            "scale_oracle_min_relative_gap": 0.02,
            "scale_oracle_max_normalized_entropy": 0.9,
            "scale_warmup_epochs": 0,
            "diversity_margin": 0.2,
            "loss_weights": {
                "forecast": 1.0,
                "bank": 0.1,
                "retrieval": 1.0,
                "scale": 0.1,
                "prototype_anchor": 0.01,
                "diversity": 0.01,
            },
        },
    }
    pretraining._train_retrieval(
        model,
        teacher,
        heads,
        dataset,
        torch.eye(2),
        config,
        tmp_path,
        "v2-stage2-original-c5-spatial-semantics",
        torch.device("cpu"),
    )
    record = json.loads(
        (tmp_path / "stage2_retrieval.jsonl").read_text().strip()
    )
    forbidden = {
        "spatial_balance_loss",
        "spatial_entropy_loss",
        "spatial_graph_loss",
        "spatial_value_diversity_loss",
        "diversity_gradient_norm",
        "diversity_update_norm",
    }
    assert forbidden.isdisjoint(record)
    payload = torch.load(
        tmp_path / "stage2_pretrained.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert payload["stage2_spatial_regularization"] is False
    assert payload["stage2_spatial_value_diversity_update"] is False
    assert "bank_head" not in payload
    assert model.temporal_bank_frozen


def test_stage3_diagnostics_are_horizon_aware() -> None:
    model = _model()
    model.eval()
    with torch.no_grad():
        target = model(torch.randn(1, 6, 2, 3), torch.eye(2), return_aux=True)
        source = model(torch.randn(1, 6, 2, 3), torch.eye(2), return_aux=True)
    diagnostics = stage3._route_diagnostics(model, target, source)
    temporal = diagnostics["temporal"]
    assert len(temporal["scale_load_by_horizon"]) == 6
    assert all(len(row) == 5 for row in temporal["scale_load_by_horizon"])
    assert len(temporal["alpha_entropy_by_horizon"]) == 6
    assert len(temporal["source_target_scale_js_by_horizon"]) == 6
    assert temporal["uniform_alpha_prediction_delta_rms"] >= 0
    assert temporal["horizon_shuffled_alpha_prediction_delta_rms"] >= 0


@pytest.mark.parametrize(
    "name",
    (
        "chengdu_to_shenzhen",
        "shenzhen_to_chengdu",
        "metrla_to_pemsbay",
        "pemsbay_to_metrla",
    ),
)
def test_formal_v2_configs_and_root_script(name: str) -> None:
    path = ROOT / "configs" / "c5_v2" / f"{name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    _validate_config(config)
    assert config["protocol_revision"] == PROTOCOL_REVISION
    assert config["model"]["candidate_id"] == "C5-V2"
    assert config["pretraining"]["scale_oracle_min_relative_gap"] == 0.02
    script = (ROOT / "c5_v2.sh").read_text(encoding="utf-8")
    assert f"configs/c5_v2/{name}.yaml" in script
    assert "tsjt_c5_v2.run --config" in script
