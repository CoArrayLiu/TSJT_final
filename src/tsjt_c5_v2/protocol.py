"""TSJT-C5-v2 三阶段正式协议、配置身份与日志辅助函数。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from tsjt_c5_v2.data.loaders import CITY_GROUPS, CITY_PROTOCOLS, TIME_FEATURE_REVISION
from tsjt_c5_v2.training import engine


PROTOCOL_REVISION = "c5-v2-horizon-conditioned-temporal-routing-v1"
FACTORY_PATH = "tsjt_c5_v2.models.c5:TSJTC5V2"
FORMAL_EPOCHS = 120

MODEL_EXACT = {
    "input_dim": 3,
    "hidden_dim": 32,
    "heads": 4,
    "dropout": 0.1,
    "canonical_history": 6,
    "gwn_residual_channels": 32,
    "gwn_dilation_channels": 32,
    "gwn_skip_channels": 64,
    "gwn_end_channels": 128,
    "gwn_blocks": 2,
    "gwn_layers": 2,
    "gwn_kernel_size": 2,
    "diffusion_order": 2,
    "use_reverse_support": True,
    "cprr_cap": 0.5,
    "temporal_bank_size": 32,
    "temporal_bank_tokens": 8,
    "temporal_bank_dim": 128,
    "temporal_retrieval_dim": 32,
    "temporal_temperature": 0.2,
    "horizon_router_dim": 64,
    "horizon_router_heads": 4,
    "horizon_router_temperature_initial": 0.5,
    "horizon_router_temperature_min": 0.1,
    "horizon_router_temperature_max": 1.0,
    "prompt_spatial_gate_initial": 0.7,
    "prompt_temporal_gate_initial": 0.3,
    "spatial_expert_count": 48,
    "spatial_key_dim": 64,
    "spatial_value_dim": 1024,
    "spatial_temperature": 0.2,
}

PRETRAINING_EXACT = {
    "teacher_epochs": 30,
    "retrieval_epochs": 30,
    "early_stopping": {
        "teacher": {
            "monitor": "validation_objective_loss",
            "min_epochs": 10,
            "patience": 5,
            "min_delta": 0.0,
        },
        "retrieval": {
            "monitor": "validation_forecast_mae",
            "min_epochs": 10,
            "patience": 8,
            "min_delta": 0.0001,
        },
    },
    "batch_size": 4,
    "learning_rate": 0.001,
    "bank_learning_rate": 0.0001,
    "teacher_heads": 4,
    "teacher_layers": 2,
    "prototype_windows": 64,
    "prototype_samples_per_scale": 8192,
    "cluster_iterations": 20,
    "teacher_temperature": 0.1,
    "scale_temperature": 0.1,
    "scale_oracle_min_relative_gap": 0.02,
    "scale_oracle_max_normalized_entropy": 0.9,
    "scale_warmup_epochs": 1,
    "diversity_margin": 0.2,
    "loss_weights": {
        "teacher_shared_alignment": 0.1,
        "teacher_specific_decorrelation": 0.05,
        "forecast": 1.0,
        "bank": 0.1,
        "retrieval": 1.0,
        "scale": 0.1,
        "prototype_anchor": 0.01,
        "diversity": 0.01,
    },
}

REGULARIZATION_EXACT = {
    "spatial_balance": 0.001,
    "spatial_entropy": 0.001,
    "spatial_graph": 0.0001,
    "spatial_value_diversity": 0.001,
    "spatial_value_margin": 0.2,
}

NODE_GRADIENT_ROUTING_EXACT = {
    "topk_ratio": 0.02,
    "topk_min": 4,
    "topk_max": 16,
    "similarity_chunk_size": 4096,
    "gate_temperature": 0.1,
    "similarity_threshold": 0.5,
    "minimum_weight": 0.05,
    "target_gradient_memory_decay": 0.9,
    "target_safe_safety_budget": 0.5,
    "eps": 1e-12,
}


MULTI_HORIZON_TSB_EXACT = {
    "protected_horizons": [1, 2, 3, 4, 5, 6],
    "memory_decay": 0.9,
    "horizon_safety_budget": 0.1,
    "scope": "parameter_tensor",
    "solver": "exact_active_set",
    "normalize_memory": True,
    "eps": 1e-12,
    "feasibility_tolerance": 1e-9,
}


def _source_target(config: Mapping[str, Any]) -> tuple[str, str]:
    sources = config["data"].get("sources", [])
    if not isinstance(sources, list) or len(sources) != 1:
        raise ValueError("C5 requires exactly one paired source city")
    return str(sources[0]["city"]).lower(), str(config["data"]["target"]["city"]).lower()


def _forecast_minutes(city: str) -> int:
    return 30 if city in {"metr-la", "pems-bay"} else 60


def _model_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    model = config.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("kwargs"), Mapping):
        raise ValueError("C5 requires model.kwargs")
    if set(model) != {"factory", "candidate_id", "kwargs"}:
        raise ValueError("C5 model top-level keys do not match the protocol")
    return copy.deepcopy(dict(model["kwargs"]))


def _runtime_config(config: Mapping[str, Any]) -> dict[str, Any]:
    runtime = copy.deepcopy(dict(config))
    runtime["model"] = _model_kwargs(config)
    return runtime


def _stamp_time_feature_revision(config: dict[str, Any]) -> None:
    configured = config["data"].get("time_feature_revision")
    if configured not in (None, TIME_FEATURE_REVISION):
        raise ValueError("configured time_feature_revision is incompatible with C5")
    config["data"]["time_feature_revision"] = TIME_FEATURE_REVISION


def _validate_data(config: Mapping[str, Any]) -> None:
    data = config["data"]
    if set(data) - {"root", "sources", "target", "time_feature_revision"}:
        raise ValueError("C5 data contains unexpected keys")
    source_city, target_city = _source_target(config)
    if source_city == target_city or not any(
        {source_city, target_city} == set(group) for group in CITY_GROUPS
    ):
        raise ValueError("C5 source and target must be distinct paired cities")
    root = Path(str(data.get("root", ""))).resolve()
    # 单个方向只依赖当前成对城市；不得因为另一个实验组尚未安装而拒绝启动。
    missing = sorted(
        str(root / city / filename)
        for city in (source_city, target_city)
        for filename in ("dataset.npy", "matrix.npy")
        if not (root / city / filename).is_file()
    )
    if missing:
        raise ValueError("C5 data root is incomplete; missing " + ", ".join(missing))

    target = data["target"]
    expected_target = CITY_PROTOCOLS[target_city]
    target_keys = {
        "city",
        *expected_target,
        "train_days",
        "train_stride",
        "test_stride",
        "allow_prior_split_history",
    }
    if set(target) != target_keys:
        raise ValueError("C5 target data keys do not match the formal protocol")
    if {key: int(target[key]) for key in expected_target} != expected_target:
        raise ValueError("C5 target sampling protocol drifted")
    if (
        int(target["train_days"]) != 2
        or int(target["train_stride"]) != 1
        or int(target["test_stride"]) != 1
        or bool(target["allow_prior_split_history"])
    ):
        raise ValueError("C5 target split protocol drifted")

    source = data["sources"][0]
    expected_source = CITY_PROTOCOLS[source_city]
    source_keys = {"city", *expected_source, "stride", "train_ratio", "val_ratio"}
    if set(source) != source_keys:
        raise ValueError("C5 source data keys do not match the formal protocol")
    if {key: int(source[key]) for key in expected_source} != expected_source:
        raise ValueError("C5 source sampling protocol drifted")
    if (
        int(source["stride"]) != 4
        or float(source["train_ratio"]) != 0.7
        or float(source["val_ratio"]) != 0.1
    ):
        raise ValueError("C5 source split protocol drifted")


def _validate_model(config: Mapping[str, Any]) -> None:
    model = config["model"]
    if model.get("factory") != FACTORY_PATH or model.get("candidate_id") != "C5-V2":
        raise ValueError("C5 model identity drifted")
    _, target = _source_target(config)
    expected = {**MODEL_EXACT, "forecast_minutes": _forecast_minutes(target)}
    kwargs = _model_kwargs(config)
    if kwargs != expected:
        missing = sorted(set(expected) - set(kwargs))
        extra = sorted(set(kwargs) - set(expected))
        changed = sorted(
            key for key in set(kwargs) & set(expected) if kwargs[key] != expected[key]
        )
        raise ValueError(
            f"C5 formal model identity drifted: missing={missing}, "
            f"extra={extra}, changed={changed}"
        )


def _validate_config(config: Mapping[str, Any]) -> None:
    required = {
        "protocol_revision",
        "run",
        "data",
        "model",
        "pretraining",
        "regularization",
        "train",
        "evaluation",
    }
    if required - set(config):
        raise ValueError(f"C5 config is missing: {sorted(required - set(config))}")
    if set(config) - required - {"notes"}:
        raise ValueError("C5 config contains unexpected sections")
    if config["protocol_revision"] != PROTOCOL_REVISION:
        raise ValueError(f"protocol_revision must be {PROTOCOL_REVISION!r}")
    source, target = _source_target(config)
    expected_run = {
        "seed": 2025,
        "device": "cuda:0",
        "output_dir": (
            f"outputs/tsjt_c5_v2_horizon_temporal_{source.replace('-', '')}_to_"
            f"{target.replace('-', '')}_seed2025"
        ),
        "num_workers": 0,
        "formal": True,
    }
    if dict(config["run"]) != expected_run:
        raise ValueError("C5 formal run identity drifted")
    _validate_data(config)
    _validate_model(config)
    if config["pretraining"] != PRETRAINING_EXACT:
        raise ValueError("C5 Stage 1 identity drifted")
    if config["regularization"] != REGULARIZATION_EXACT:
        raise ValueError("C5 regularization identity drifted")
    expected_train = {
        "epochs": FORMAL_EPOCHS,
        "target_batch_size": 4,
        "source_batch_size": 124,
        "source_microbatch_size": 124,
        "gamma_target": 0.001,
        "gamma_source": 0.0005,
        "gamma_diversity": 0.001,
        "node_gradient_routing": NODE_GRADIENT_ROUTING_EXACT,
        "multi_horizon_tsb": MULTI_HORIZON_TSB_EXACT,
        "early_stopping": {
            "monitor": "target_train_eval_mae",
            "patience": 10,
            "min_delta": 0.0,
        },
    }
    if config["train"] != expected_train:
        raise ValueError("C5 formal Stage 3 identity drifted")
    expected_evaluation = {
        "batch_size": 64,
        "report_horizons": [1, 3, 6],
        "mape_epsilon": 1e-5,
    }
    if config["evaluation"] != expected_evaluation:
        raise ValueError("C5 formal evaluation identity drifted")


def _repair_log(path: Path, checkpoint: Mapping[str, Any]) -> None:
    records = []
    if path.exists():
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    epoch = int(checkpoint["epoch"])
    if len(records) > epoch:
        raise RuntimeError("C5 training log is ahead of checkpoint")
    if len(records) < epoch:
        if len(records) != epoch - 1:
            raise RuntimeError("C5 log/checkpoint gap is not safely repairable")
        engine._append_jsonl(path, checkpoint["epoch_record"])


def _reported_metrics(
    test: Mapping[str, Any], report_horizons: tuple[int, ...]
) -> dict[str, Any]:
    all_metrics = test.get("metrics", {})
    reported: dict[str, Any] = {}
    for method in ("model", "persistence"):
        values = all_metrics.get(method, {})
        steps = [int(step) for step in values.get("horizon_steps", [])]
        reported[method] = {}
        for step in report_horizons:
            if step not in steps:
                raise RuntimeError(f"C5 evaluation lacks horizon {step}")
            index = steps.index(step)
            reported[method][str(step)] = {
                "mae": float(values["mae"][index]),
                "mape": float(values["mape"][index]),
                "count": int(values["count"][index]),
            }
    return reported


__all__ = [
    "FACTORY_PATH",
    "FORMAL_EPOCHS",
    "MODEL_EXACT",
    "MULTI_HORIZON_TSB_EXACT",
    "NODE_GRADIENT_ROUTING_EXACT",
    "PRETRAINING_EXACT",
    "PROTOCOL_REVISION",
    "REGULARIZATION_EXACT",
    "_model_kwargs",
    "_repair_log",
    "_reported_metrics",
    "_runtime_config",
    "_source_target",
    "_stamp_time_feature_revision",
    "_validate_config",
]
