"""TSJT-C5-v2 三阶段正式入口、可恢复训练与一次性 official-test 状态机。"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import yaml

from tsjt_c5_v2.data.loaders import (
    build_source_train_validation_loaders,
    build_target_test_loader,
)

from tsjt_c5_v2.models.c5 import TSJTC5V2
from tsjt_c5_v2.protocol import (
    FACTORY_PATH,
    PROTOCOL_REVISION,
    _model_kwargs,
    _repair_log,
    _reported_metrics,
    _runtime_config,
    _source_target,
    _stamp_time_feature_revision,
    _validate_config,
)
from tsjt_c5_v2.training import engine, multi_horizon_tsb, router_gradient, stage3
from tsjt_c5_v2.training.pretraining import pretrain_source_model


FINAL_METRICS_NAME = "c5_v2_metrics.json"


def _training_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """提取判断收敛、优化稳定性和路由健康度所需的逐 epoch 摘要。"""

    def selected(value: Any, names: Sequence[str]) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        return {
            name: copy.deepcopy(value[name])
            for name in names
            if name in value
        }

    summary = selected(
        record,
        (
            "epoch",
            "elapsed_seconds",
            "logical_updates",
            "target_samples",
            "source_samples",
            "target_train_eval_mae",
            "transfer_mode",
            "official_test_evaluations",
        ),
    )
    summary["record_kind"] = "epoch_summary"
    summary["detail_log"] = "train_diagnostics.jsonl"
    summary["early_stopping"] = selected(
        record.get("early_stopping"),
        (
            "monitor",
            "improved",
            "best_epoch",
            "best_target_train_eval_mae",
            "bad_epochs",
            "patience",
            "stopped",
        ),
    )
    summary["target_losses"] = selected(
        record.get("target_losses"), ("forecast", "domain_objective")
    )
    summary["source_losses"] = selected(
        record.get("source_losses"),
        ("unweighted_forecast", "forecast", "domain_objective"),
    )
    summary["node_gradient_routing"] = selected(
        record.get("node_gradient_routing"),
        (
            "node_utility_mean",
            "node_weight_mean",
            "node_weight_min",
            "node_weight_max",
            "effective_source_node_ratio",
            "actual_topk",
        ),
    )

    multi_horizon = record.get("multi_horizon_tsb")
    summary["multi_horizon_tsb"] = selected(
        multi_horizon,
        (
            "aggregate_conflict_ratio",
            "source_gradient_retention_ratio",
            "projection_correction_ratio",
            "max_constraint_violation",
            "active_constraints",
            "horizon_gradient_memory_step",
        ),
    )
    horizon_records = (
        multi_horizon.get("horizons")
        if isinstance(multi_horizon, Mapping)
        else None
    )
    if isinstance(horizon_records, Mapping):
        summary["multi_horizon_tsb"]["horizons"] = {
            str(horizon): selected(
                horizon_records.get(str(horizon)),
                ("memory_norm", "conflict_ratio", "active_ratio"),
            )
            for horizon in (1, 2, 3, 4, 5, 6)
        }

    diagnostics = record.get("diagnostics")
    summary["diagnostics"] = selected(
        diagnostics,
        (
            "conflict_ratio",
            "target_grad_norm",
            "source_grad_norm",
            "filtered_source_grad_norm",
            "scaled_filtered_source_grad_norm",
            "target_gradient_memory_norm",
            "target_gradient_memory_step",
            "target_memory_target_dot",
            "target_memory_source_dot",
            "target_safe_source_scale",
            "target_safe_scaled",
            "total_update_norm",
        ),
    )
    routes = diagnostics.get("routes") if isinstance(diagnostics, Mapping) else None
    if isinstance(routes, Mapping):
        summary["routes"] = {
            "cumulative_parameter_change_norm": copy.deepcopy(
                routes.get("cumulative_parameter_change_norm", {})
            ),
            "spatial": selected(
                routes.get("spatial"),
                (
                    "effective_expert_count",
                    "mean_max_probability",
                    "route_entropy",
                    "prompt_rms",
                    "fusion_role",
                ),
            ),
            "temporal": selected(
                routes.get("temporal"),
                (
                    "scale_load_by_horizon",
                    "alpha_entropy",
                    "alpha_entropy_by_horizon",
                    "alpha_max_probability",
                    "alpha_max_probability_by_horizon",
                    "horizon_time_attention",
                    "router_temperature",
                    "uniform_alpha_prediction_delta_rms",
                    "horizon_shuffled_alpha_prediction_delta_rms",
                    "cross_attention_entropy",
                    "prompt_rms",
                    "fusion_role",
                    "source_target_scale_js",
                    "source_target_scale_js_by_horizon",
                    "source_target_prototype_js",
                ),
            ),
        }

    summary["regularization"] = selected(
        record.get("regularization"),
        (
            "spatial_value_diversity_loss",
            "diversity_gradient_norm",
            "diversity_update_norm",
        ),
    )
    summary["temporal_value_audit"] = selected(
        record.get("temporal_value_audit"),
        ("changed_elements", "grad_is_none", "requires_grad"),
    )
    return summary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _migrate_legacy_training_log(
    summary_path: Path, diagnostics_path: Path
) -> None:
    """把旧版详细 train.jsonl 无损拆成摘要与诊断日志。

    先原子写 diagnostics，再原子改写 summary；若两步之间中断，下次调用会根据
    train.jsonl 仍含 parameter_blocks 这一身份完成剩余改写。
    """
    if not summary_path.is_file():
        return
    records = _read_jsonl(summary_path)
    legacy = bool(records) and all(
        isinstance(record.get("diagnostics"), Mapping)
        and "parameter_blocks" in record["diagnostics"]
        for record in records
    )
    if diagnostics_path.is_file():
        if legacy:
            engine._atomic_jsonl(
                summary_path, [_training_summary(record) for record in records]
            )
        return
    if not legacy:
        raise RuntimeError("C5 summary log exists without its diagnostics log")
    engine._atomic_jsonl(diagnostics_path, records)
    engine._atomic_jsonl(
        summary_path, [_training_summary(record) for record in records]
    )


class _OneShotLoader:
    def __init__(self, loader: Any) -> None:
        self.loader = loader
        self.iterated = False

    def __iter__(self) -> Any:
        if self.iterated:
            raise RuntimeError("official C5 test loader cannot be iterated twice")
        self.iterated = True
        return iter(self.loader)

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)


def build_model(config: Mapping[str, Any]) -> tuple[TSJTC5V2, str]:
    _validate_config(config)
    model = TSJTC5V2(**_model_kwargs(config))
    report = model.architecture_report()
    expected = {
        "temporal_value_parameters": 163840,
        "temporal_retrieval_parameters": 139151,
        "spatial_router_parameters": 612912,
        "spatial_query_mlp_parameters": 91072,
        "spatial_expert_key_parameters": 3072,
        "spatial_expert_value_parameters": 49152,
        "spatial_value_decoder_parameters": 469568,
        "prompt_fusion_parameters": 66,
        "horizon_decoder_parameters": 53761,
        "cprr_parameters": 198,
    }
    for name, value in expected.items():
        if report[name] != value:
            raise RuntimeError(f"C5 architecture identity drifted: {name}={report[name]}")
    if model.temporal_bank.__class__.__module__ != "tsjt_c5_v2.models.temporal_bank":
        raise RuntimeError("C5 must use its local Temporal Bank implementation")
    if model.spatial_router.__class__.__module__ != "tsjt_c5_v2.models.spatial_router":
        raise RuntimeError("C5 must use its local fixed K/V Router implementation")
    if not model.temporal_bank_frozen:
        raise RuntimeError("C5 Temporal Bank Value must start frozen")
    if model.output_decoder.canonical_steps != 6:
        raise RuntimeError("C5 six-step Decoder identity drifted")
    return model, FACTORY_PATH


def _guarded_prepare_output(
    config_path: Path,
    config: dict[str, Any],
    device: torch.device,
    argv: Sequence[str],
) -> tuple[Path, str]:
    output = Path(config["run"]["output_dir"]).resolve()
    config_hash = engine._canonical_hash(config)
    if output.exists():
        resolved = output / "resolved_config.json"
        if not output.is_dir() or not resolved.is_file():
            raise RuntimeError("pre-existing C5 output is unrecognized and immutable")
        previous = json.loads(resolved.read_text(encoding="utf-8"))
        if engine._canonical_hash(previous) != config_hash:
            raise RuntimeError("C5 output belongs to another configuration")
    return engine._prepare_output(config_path, config, device, argv)


def _checkpoint_identity(
    payload: Mapping[str, Any],
    model: TSJTC5V2,
    parameter_names: Sequence[str],
    config_hash: str,
    horizons: Sequence[int],
) -> None:
    if payload.get("config_hash") != config_hash:
        raise RuntimeError("Stage 3 checkpoint config hash mismatch")
    if payload.get("protocol_revision") != PROTOCOL_REVISION:
        raise RuntimeError("Stage 3 checkpoint protocol revision mismatch")
    if tuple(payload.get("stage3_parameter_names", ())) != tuple(parameter_names):
        raise RuntimeError("Stage 3 checkpoint parameter ordering mismatch")
    model._stage3_initial_state = payload.get("stage3_initial_state")
    stage3._validate_stage3_initial_state(model, model.stage3_named_parameters())
    stage3._assert_finite_tensors("checkpoint Stage 3 parameter", model.stage3_parameters())
    router_gradient.restore_target_gradient_memory(
        model,
        model.stage3_parameters(),
        payload.get("target_gradient_memory"),
    )
    multi_horizon_tsb.restore_horizon_gradient_memory(
        model,
        model.stage3_parameters(),
        payload.get("horizon_gradient_memory"),
        horizons=horizons,
    )
    if payload.get("official_test_evaluations") != 0:
        raise RuntimeError("Stage 3 checkpoint official-test counter mismatch")
    model.assert_temporal_value_unchanged()
    audit = model.temporal_bank.frozen_value_audit()
    if payload.get("temporal_value_hash") != audit["hash"]:
        raise RuntimeError("Stage 3 checkpoint Temporal Value hash mismatch")
    saved_anchor = payload.get("temporal_value_anchor")
    if not isinstance(saved_anchor, torch.Tensor) or not torch.equal(
        saved_anchor.cpu(), model.temporal_bank.value_anchor.detach().cpu()
    ):
        raise RuntimeError("Stage 3 checkpoint saved Value anchor mismatch")
    if audit["hash"] != audit["anchor_hash"] or audit["changed_elements"] != 0:
        raise RuntimeError("Stage 3 checkpoint Temporal Value anchor mismatch")


def _checkpoint_data_identity(
    payload: Mapping[str, Any], data_fingerprints: Any
) -> None:
    if payload.get("data_fingerprints") != data_fingerprints:
        raise RuntimeError("Stage 3 checkpoint data fingerprint mismatch")


def _final_checkpoint_identity(payload: Mapping[str, Any]) -> None:
    terminal = payload.get("training_terminal_state")
    if not isinstance(terminal, Mapping):
        raise RuntimeError("C5 final checkpoint lacks terminal training state")
    trained_epochs = int(terminal.get("trained_epochs", -1))
    best_epoch = int(terminal.get("best_epoch", -1))
    bad_epochs = int(terminal.get("bad_epochs", -1))
    best_mae = float(terminal.get("best_target_train_eval_mae", float("nan")))
    if (
        trained_epochs < best_epoch
        or best_epoch != int(payload.get("epoch", -1))
        or best_epoch <= 0
        or bad_epochs < 0
        or not math.isfinite(best_mae)
    ):
        raise RuntimeError("C5 final checkpoint terminal training state is invalid")


def _load_stage3_checkpoint(
    path: Path,
    model: TSJTC5V2,
    config_hash: str,
    parameter_names: Sequence[str],
    horizons: Sequence[int],
    *,
    restore_rng: bool,
) -> dict[str, Any]:
    payload = engine._load_checkpoint(
        path, model, config_hash, restore_rng=restore_rng
    )
    _checkpoint_identity(payload, model, parameter_names, config_hash, horizons)
    return payload


def run_formal_state_machine(
    config: dict[str, Any],
    output_dir: Path,
    config_hash: str,
    device: torch.device,
    data_bundle: tuple[Any, ...],
    model: TSJTC5V2,
    *,
    train_epoch: Any = stage3.train_epoch,
    target_train_evaluator: Any = engine._evaluate_target_train_mae,
    test_loader_factory: Any | None = None,
    evaluator: Any = engine._evaluate_full_test,
) -> Path:
    """训练/恢复 Stage 3；final checkpoint 固化后只允许一次 official test。"""
    complete = output_dir / "complete.json"
    metrics = output_dir / FINAL_METRICS_NAME
    evaluation_started = output_dir / "evaluation_started.json"
    final_path = output_dir / "final.pt"
    log_path = output_dir / "train.jsonl"
    diagnostics_log_path = output_dir / "train_diagnostics.jsonl"
    _migrate_legacy_training_log(log_path, diagnostics_log_path)
    fingerprint_path = output_dir / "city_fingerprints.json"
    data_fingerprints = (
        json.loads(fingerprint_path.read_text(encoding="utf-8"))
        if fingerprint_path.is_file()
        else None
    )
    durable_parameter_names = tuple(name for name, _ in model.stage3_named_parameters())
    protected_horizons = tuple(
        int(value)
        for value in config["train"]["multi_horizon_tsb"]["protected_horizons"]
    )
    if complete.is_file():
        if not metrics.is_file() or not final_path.is_file() or not evaluation_started.is_file():
            raise RuntimeError("completed C5 output lacks durable artifacts")
        completion = json.loads(complete.read_text(encoding="utf-8"))
        result = json.loads(metrics.read_text(encoding="utf-8"))
        marker = json.loads(evaluation_started.read_text(encoding="utf-8"))
        if (
            completion.get("config_hash") != config_hash
            or completion.get("test_evaluations") != 1
            or result.get("config_hash") != config_hash
            or result.get("protocol_revision") != PROTOCOL_REVISION
            or result.get("test_evaluations") != 1
            or marker.get("config_hash") != config_hash
            or marker.get("test_evaluations_started") != 1
        ):
            raise RuntimeError("completed C5 artifacts are incompatible")
        final_payload = _load_stage3_checkpoint(
            final_path, model, config_hash, durable_parameter_names, protected_horizons, restore_rng=False
        )
        _checkpoint_data_identity(final_payload, data_fingerprints)
        _final_checkpoint_identity(final_payload)
        return metrics
    if metrics.is_file():
        result = json.loads(metrics.read_text(encoding="utf-8"))
        if (
            result.get("config_hash") != config_hash
            or result.get("protocol_revision") != PROTOCOL_REVISION
            or result.get("test_evaluations") != 1
        ):
            raise RuntimeError("existing C5 metrics are incompatible")
        if not evaluation_started.is_file() or not final_path.is_file():
            raise RuntimeError("C5 metrics lack evaluation/checkpoint evidence")
        marker = json.loads(evaluation_started.read_text(encoding="utf-8"))
        if (
            marker.get("config_hash") != config_hash
            or marker.get("test_evaluations_started") != 1
        ):
            raise RuntimeError("C5 evaluation counter is incompatible")
        final_payload = _load_stage3_checkpoint(
            final_path, model, config_hash, durable_parameter_names, protected_horizons, restore_rng=False
        )
        _checkpoint_data_identity(final_payload, data_fingerprints)
        _final_checkpoint_identity(final_payload)
        engine._atomic_json(
            complete,
            {
                "config_hash": config_hash,
                "checkpoint": str(final_path),
                "checkpoint_epoch": int(final_payload["epoch"]),
                "c5_v2_metrics": str(metrics),
                "test_evaluations": 1,
            },
        )
        return metrics
    if evaluation_started.exists():
        raise RuntimeError("C5 official evaluation was interrupted; refusing second access")

    (
        target_loaders,
        target_adjacency,
        stats,
        target_protocol,
        source_loaders,
        source_adjacencies,
        _,
    ) = data_bundle[:7]
    model.to(device)
    model.assert_temporal_value_unchanged()
    named_parameters = model.stage3_named_parameters()
    parameter_names = tuple(name for name, _ in named_parameters)
    parameters = tuple(parameter for _, parameter in named_parameters)
    if any(parameter is model.temporal_bank.bank for parameter in parameters):
        raise RuntimeError("Temporal Bank Value entered Stage 3 trainable tuple")
    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    start_epoch = best_epoch = bad_epochs = 0
    best_mae = float("inf")
    stopped = False
    if last_path.is_file():
        payload = _load_stage3_checkpoint(
            last_path,
            model,
            config_hash,
            parameter_names,
            protected_horizons,
            restore_rng=True,
        )
        _checkpoint_data_identity(payload, data_fingerprints)
        start_epoch = int(payload["epoch"])
        best_epoch = int(payload["best_epoch"])
        best_mae = float(payload["best_target_train_eval_mae"])
        bad_epochs = int(payload["bad_epochs"])
        stopped = bool(payload["stopped_early"])
        if start_epoch < 1 or start_epoch > int(config["train"]["epochs"]):
            raise RuntimeError("Stage 3 checkpoint epoch is outside the formal schedule")
        if best_epoch < 0 or best_epoch > start_epoch or bad_epochs < 0:
            raise RuntimeError("Stage 3 checkpoint early-stopping state is invalid")
        if best_epoch and not math.isfinite(best_mae):
            raise RuntimeError("Stage 3 checkpoint best MAE is non-finite")
        if stopped and not best_epoch:
            raise RuntimeError("Stage 3 stopped checkpoint has no selected epoch")
        if best_epoch == start_epoch:
            early_record = payload.get("epoch_record", {}).get("early_stopping", {})
            if not early_record.get("improved"):
                raise RuntimeError("Stage 3 selected last epoch lacks improvement evidence")
            # last.pt 先于 best.pt 原子落盘；若中断发生在两者之间，可由 last 安全修复。
            engine._atomic_checkpoint(best_path, payload)
        elif best_epoch and not best_path.is_file():
            raise RuntimeError("Stage 3 checkpoint lacks the selected best artifact")
        _repair_log(diagnostics_log_path, payload)
        summary_payload = {
            **payload,
            "epoch_record": _training_summary(payload["epoch_record"]),
        }
        _repair_log(log_path, summary_payload)
    elif (
        log_path.exists()
        or diagnostics_log_path.exists()
        or best_path.exists()
        or final_path.exists()
    ):
        raise RuntimeError("C5 output contains orphan Stage 3 evidence")
    else:
        model._stage3_initial_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in named_parameters
        }
        stage3._validate_stage3_initial_state(model, named_parameters)
        router_gradient.initialize_target_gradient_memory(model, parameters)
        multi_horizon_tsb.initialize_horizon_gradient_memory(
            model, parameters, protected_horizons
        )

    early_stopping = config["train"]["early_stopping"]
    monitor = str(early_stopping["monitor"])
    patience = int(early_stopping["patience"])
    min_delta = float(early_stopping["min_delta"])
    last_epoch = start_epoch
    for epoch in range(start_epoch + 1, int(config["train"]["epochs"]) + 1):
        if stopped:
            break
        record = dict(
            train_epoch(
                model,
                parameters,
                epoch,
                config,
                target_loaders["train"].dataset,
                target_adjacency,
                {city: loader.dataset for city, loader in source_loaders.items()},
                source_adjacencies,
                device,
            )
        )
        stage3._assert_finite_tree("stage3_epoch_record", record)
        model.assert_temporal_value_unchanged()
        value_audit = model.temporal_bank.frozen_value_audit()
        if value_audit["changed_elements"] != 0:
            raise RuntimeError("Temporal Bank Value changed after Stage 3 epoch")
        record.update(
            {
                "epoch": epoch,
                "transfer_mode": "router_node_weighted_multi_horizon_tsb_target_safe",
                "official_test_evaluations": 0,
                "temporal_value_audit": {
                    **value_audit,
                    "in_trainable_parameters": False,
                },
            }
        )
        current_mae = float(
            target_train_evaluator(
                model,
                target_loaders["train"].dataset,
                target_adjacency,
                int(target_protocol["horizon"]),
                config,
                device,
            )
        )
        if not math.isfinite(current_mae):
            raise RuntimeError("non-finite target-train evaluation MAE")
        improved = current_mae < best_mae - min_delta
        if improved:
            best_mae, best_epoch, bad_epochs = current_mae, epoch, 0
        else:
            bad_epochs += 1
        stopped = bad_epochs >= patience
        record["target_train_eval_mae"] = current_mae
        record["early_stopping"] = {
            "monitor": monitor,
            "improved": improved,
            "best_epoch": best_epoch,
            "best_target_train_eval_mae": best_mae,
            "bad_epochs": bad_epochs,
            "patience": patience,
            "stopped": stopped,
        }
        payload = {
            "model": model.state_dict(),
            "epoch": epoch,
            "config_hash": config_hash,
            "protocol_revision": PROTOCOL_REVISION,
            "data_fingerprints": data_fingerprints,
            "rng_state": engine._rng_state(),
            "epoch_record": record,
            "best_epoch": best_epoch,
            "best_target_train_eval_mae": best_mae,
            "stage3_initial_state": model._stage3_initial_state,
            "bad_epochs": bad_epochs,
            "stopped_early": stopped,
            "stage1_checkpoint": str(output_dir / "stage1_value.pt"),
            "temporal_value_anchor": model.temporal_bank.value_anchor.detach().cpu(),
            "temporal_value_hash": value_audit["hash"],
            "stage3_parameter_names": parameter_names,
            "target_gradient_memory": router_gradient.export_target_gradient_memory(model),
            "horizon_gradient_memory": (
                multi_horizon_tsb.export_horizon_gradient_memory(model)
            ),
            "official_test_evaluations": 0,
        }
        engine._atomic_checkpoint(last_path, payload)
        if improved:
            engine._atomic_checkpoint(best_path, payload)
        engine._append_jsonl(diagnostics_log_path, record)
        engine._append_jsonl(log_path, _training_summary(record))
        last_epoch = epoch
        if stopped:
            break

    if last_epoch <= 0 or not best_path.is_file():
        raise RuntimeError("C5 best checkpoint missing; official test refused")
    best_payload = _load_stage3_checkpoint(
        best_path, model, config_hash, parameter_names, protected_horizons, restore_rng=False
    )
    _checkpoint_data_identity(best_payload, data_fingerprints)
    if int(best_payload["epoch"]) != best_epoch:
        raise RuntimeError("C5 best checkpoint does not match selection state")
    terminal_state = {
        "trained_epochs": last_epoch,
        "best_epoch": best_epoch,
        "best_target_train_eval_mae": best_mae,
        "bad_epochs": bad_epochs,
        "stopped_early": stopped,
    }
    final_checkpoint = {**best_payload, "training_terminal_state": terminal_state}
    engine._atomic_checkpoint(final_path, final_checkpoint)
    final_payload = _load_stage3_checkpoint(
        final_path, model, config_hash, parameter_names, protected_horizons, restore_rng=False
    )
    _checkpoint_data_identity(final_payload, data_fingerprints)
    if final_payload.get("training_terminal_state") != terminal_state:
        raise RuntimeError("C5 final checkpoint terminal state mismatch")
    _final_checkpoint_identity(final_payload)
    engine._atomic_json(
        evaluation_started,
        {
            "config_hash": config_hash,
            "checkpoint": str(final_path),
            "trained_epochs": last_epoch,
            "checkpoint_epoch": int(final_payload["epoch"]),
            "test_evaluations_started": 1,
        },
    )
    evaluation_protocol = dict(target_protocol)
    if test_loader_factory is None:
        _, target_city = _source_target(config)
        raw_test_loader, test_adjacency, official_test_protocol = (
            build_target_test_loader(
                Path(config["data"]["root"]),
                target_city,
                stats,
                batch_size=int(config["evaluation"]["batch_size"]),
                seed=int(config["run"]["seed"]),
                train_days=int(config["data"]["target"]["train_days"]),
                test_stride=int(config["data"]["target"]["test_stride"]),
                num_workers=int(config["run"].get("num_workers", 0)),
                pin_memory=device.type == "cuda",
            )
        )
        test_adjacency = test_adjacency.to(device)
        if not torch.equal(test_adjacency, target_adjacency):
            raise RuntimeError("official-test adjacency differs from Stage 3 target graph")
        evaluation_protocol["official_test"] = official_test_protocol
        protocol_path = output_dir / "protocol.json"
        if protocol_path.is_file():
            protocol_record = json.loads(protocol_path.read_text(encoding="utf-8"))
            protocol_record["target"] = evaluation_protocol
            engine._atomic_json(protocol_path, protocol_record)
    else:
        test_dataset = target_loaders.get("test", target_loaders["train"]).dataset
        raw_test_loader = test_loader_factory(test_dataset)
    test_loader = _OneShotLoader(raw_test_loader)
    report_horizons = tuple(int(step) for step in config["evaluation"]["report_horizons"])
    test = evaluator(
        model,
        test_loader,
        target_adjacency,
        stats,
        int(target_protocol["horizon"]),
        device,
        mape_epsilon=float(config["evaluation"]["mape_epsilon"]),
    )
    result = {
        "config_hash": config_hash,
        "protocol_revision": PROTOCOL_REVISION,
        "seed": int(config["run"]["seed"]),
        "trained_epochs": last_epoch,
        "checkpoint": str(final_path),
        "checkpoint_epoch": int(final_payload["epoch"]),
        "model_factory": FACTORY_PATH,
        "transfer_mode": "paired_city_multi_horizon_tsb_target_safe",
        "pretraining": json.loads((output_dir / "pretraining.json").read_text(encoding="utf-8")),
        "selection": "minimum fixed-weight eval-mode target training MAE",
        "early_stopping": {
            "monitor": monitor,
            "patience": patience,
            "min_delta": min_delta,
            "stopped_early": stopped,
            "best_epoch": best_epoch,
            "best_target_train_eval_mae": best_mae,
        },
        "temporal_value_audit": model.temporal_bank.frozen_value_audit(),
        "test_evaluations": 1,
        "test": test,
        "reported_horizons": list(report_horizons),
        "reported_metrics": _reported_metrics(test, report_horizons),
        "mape_definition": "mean(abs(pred-target)/max(abs(target),1e-5))*100",
        "protocol": evaluation_protocol,
    }
    stage3._assert_finite_tree("official_test_result", result)
    engine._atomic_json(metrics, result)
    engine._atomic_json(
        complete,
        {
            "config_hash": config_hash,
            "checkpoint": str(final_path),
            "checkpoint_epoch": int(final_payload["epoch"]),
            "c5_v2_metrics": str(metrics),
            "test_evaluations": 1,
        },
    )
    return metrics


def run(
    config_path: str | Path,
    argv: Sequence[str] | None = None,
) -> Path:
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("C5 configuration root must be a mapping")
    _validate_config(config)
    _stamp_time_feature_revision(config)
    engine._set_seed(int(config["run"]["seed"]))
    device = engine._resolve_device(str(config["run"]["device"]))
    model, _ = build_model(config)
    output_dir, config_hash = _guarded_prepare_output(
        config_path, config, device, argv or sys.argv
    )
    source_city, target_city = _source_target(config)
    data_root = Path(config["data"]["root"])
    # Stage 1 只物化源城市 train/validation；此时不加载目标城市或 official test。
    source_spec = config["data"]["sources"][0]
    source_stage1_loaders, source_stage1_adjacency, _, _ = (
        build_source_train_validation_loaders(
            data_root,
            source_city,
            batch_size=int(config["train"]["source_microbatch_size"]),
            seed=int(config["run"]["seed"]) + 1,
            stride=int(source_spec["stride"]),
            train_ratio=float(source_spec["train_ratio"]),
            val_ratio=float(source_spec["val_ratio"]),
            num_workers=int(config["run"].get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
    )
    engine._fingerprint_data(data_root, [source_city], output_dir)
    pretrain_source_model(
        model,
        source_city,
        source_stage1_loaders["train"].dataset,
        source_stage1_adjacency.to(device),
        config,
        output_dir,
        config_hash,
        device,
        source_validation_dataset=source_stage1_loaders["validation"].dataset,
    )
    # Stage 2 retrieval checkpoint 固化后才允许物化 paired target 与 official-test 边界。
    engine._fingerprint_data(data_root, [source_city, target_city], output_dir)
    runtime = _runtime_config(config)
    data_bundle = engine._make_data(runtime, device, output_dir)
    return run_formal_state_machine(
        config, output_dir, config_hash, device, data_bundle, model
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TSJT-C5-v2 multi-horizon paired-city runner")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    artifact = run(args.config, argv or sys.argv)
    print(json.dumps({"artifact": str(artifact)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FACTORY_PATH",
    "FINAL_METRICS_NAME",
    "build_model",
    "run",
    "run_formal_state_machine",
]
