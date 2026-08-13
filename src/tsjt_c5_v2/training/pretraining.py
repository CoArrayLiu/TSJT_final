"""C5 的源域五尺度 Teacher、Bank 初始化和 Student 检索蒸馏。

正式路径接收唯一源城市的训练与紧随其后的验证 ``ForecastWindowDataset``。
训练段用于梯度更新和原型发现，验证段只用于 Stage 1/2 early stopping；整个预训练
过程都不会读取目标城市验证或测试样本。
三个阶段分别持久化，支持 epoch 边界恢复：

``stage1_teacher_last.pt -> stage1_teacher_final.pt -> stage1_value.pt ->``
``stage2_retrieval_last.pt -> stage2_pretrained.pt -> pretraining.json``。
"""

from __future__ import annotations

from itertools import combinations
import math
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from tsjt_c5_v2.training import engine
from tsjt_c5_v2.data.pretraining import MultiScalePretrainingDataset
from tsjt_c5_v2.models.c5 import TSJTC5V2
from tsjt_c5_v2.models.temporal_bank import (
    DEFAULT_SCALES,
    MultiScaleTemporalTeacher,
    discover_medoid_prototypes,
)


class _AttentionPool(nn.Module):
    """用可学习 query 汇聚 M 个有序 Teacher token。"""

    def __init__(self, temporal_dim: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(temporal_dim))
        nn.init.normal_(self.query, std=temporal_dim ** -0.5)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum("bnmd,d->bnm", tokens, self.query)
        weights = torch.softmax(scores / (tokens.shape[-1] ** 0.5), dim=-1)
        return torch.einsum("bnm,bnmd->bnd", weights, tokens)


class _TeacherFutureHeads(nn.Module):
    """共享预测头，用 horizon/scale embedding 保留物理步与尺度身份。"""

    def __init__(self, temporal_dim: int, horizon: int = 6) -> None:
        super().__init__()
        if horizon != 6:
            raise ValueError("V2 Teacher predicts exactly six horizons")
        self.pooler = _AttentionPool(temporal_dim)
        self.horizon_embeddings = nn.Parameter(torch.empty(horizon, temporal_dim))
        self.scale_embeddings = nn.Parameter(
            torch.empty(len(DEFAULT_SCALES), temporal_dim)
        )
        nn.init.normal_(self.horizon_embeddings, std=temporal_dim ** -0.5)
        nn.init.normal_(self.scale_embeddings, std=temporal_dim ** -0.5)
        self.shared_head = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Linear(temporal_dim, temporal_dim),
            nn.GELU(),
            nn.Linear(temporal_dim, 1),
        )

    def forward(
        self, tokens: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        predictions: dict[str, torch.Tensor] = {}
        for scale_index, scale in enumerate(DEFAULT_SCALES):
            pooled = self.pooler(tokens[scale])
            conditioned = (
                pooled[:, :, None, :]
                + self.horizon_embeddings[None, None, :, :]
                + self.scale_embeddings[scale_index][None, None, None, :]
            )
            predictions[scale] = self.shared_head(conditioned).squeeze(-1)
        return predictions


def _sample_minutes(city: str) -> int:
    return 5 if city in {"metr-la", "pems-bay"} else 10


def _make_dataset(source_dataset: Any, city: str) -> MultiScalePretrainingDataset:
    """从 C5 本地 split 特征创建严格 split-contained 多尺度窗口。"""
    return MultiScalePretrainingDataset(
        source_dataset.features,
        source_dataset.time_range,
        sample_minutes=_sample_minutes(city),
        query_history=6,
        horizon=6,
        stride=int(source_dataset.stride),
    )


def _loader(
    dataset: Any,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def _repair_phase_log(path: Path, payload: Mapping[str, Any]) -> None:
    """仅修复 checkpoint 已写入而 JSONL 尾记录尚未写入的一次中断。"""
    records = []
    if path.exists():
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    epoch = int(payload["epoch"])
    if len(records) > epoch:
        raise RuntimeError("pretraining log is ahead of its checkpoint")
    if len(records) < epoch:
        if len(records) != epoch - 1:
            raise RuntimeError("pretraining log/checkpoint gap is not repairable")
        engine._append_jsonl(path, payload["record"])



def _repair_diagnostics_log(path: Path, payload: Mapping[str, Any]) -> None:
    records = []
    if path.exists():
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    epoch = int(payload["epoch"])
    if len(records) > epoch:
        raise RuntimeError("Stage 2 diagnostics log is ahead of checkpoint")
    if len(records) < epoch:
        record = payload.get("diagnostics_record")
        if len(records) != epoch - 1 or not isinstance(record, Mapping):
            raise RuntimeError("Stage 2 diagnostics log/checkpoint gap is not repairable")
        engine._append_jsonl(path, record)

def _move_batch(
    batch: tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    query, histories, target = batch
    return (
        query.to(device, non_blocking=True),
        {
            scale: value.to(device, non_blocking=True)
            for scale, value in histories.items()
        },
        target.to(device, non_blocking=True),
    )


def _teacher_losses(
    tokens: Mapping[str, torch.Tensor],
    shared_tokens: Mapping[str, torch.Tensor],
    specific_tokens: Mapping[str, torch.Tensor],
    predictions: Mapping[str, torch.Tensor],
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_bnh = target[..., 0].permute(0, 2, 1)
    future = torch.stack(
        [F.l1_loss(predictions[scale], target_bnh) for scale in DEFAULT_SCALES]
    ).mean()
    shared = [
        F.normalize(shared_tokens[scale].mean(dim=2), dim=-1)
        for scale in DEFAULT_SCALES
    ]
    shared_alignment = torch.stack(
        [
            1.0 - (shared[left] * shared[right]).sum(dim=-1).mean()
            for left, right in combinations(range(len(shared)), 2)
        ]
    ).mean()
    specific = [
        F.normalize(specific_tokens[scale].mean(dim=2), dim=-1)
        for scale in DEFAULT_SCALES
    ]
    specific_decorrelation = torch.stack(
        [
            (specific[left] * specific[right]).sum(dim=-1).square().mean()
            for left, right in combinations(range(len(specific)), 2)
        ]
    ).mean()
    return future, shared_alignment, specific_decorrelation


def _clone_module_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in module.state_dict().items()
    }



def _validate_checkpoint_identity(
    payload: Mapping[str, Any], config_hash: str, label: str
) -> None:
    if payload.get("config_hash") != config_hash:
        raise RuntimeError(f"{label} checkpoint belongs to another C5 config")
    if tuple(payload.get("scales", ())) != DEFAULT_SCALES:
        raise RuntimeError(
            f"{label} checkpoint scales must be exactly {DEFAULT_SCALES}"
        )


@torch.no_grad()
def _evaluate_teacher_validation(
    teacher: MultiScaleTemporalTeacher,
    heads: _TeacherFutureHeads,
    loader: DataLoader,
    shared_weight: float,
    specific_weight: float,
    device: torch.device,
) -> dict[str, float]:
    teacher.eval()
    heads.eval()
    future_sum = shared_sum = specific_sum = 0.0
    samples = 0
    for batch in loader:
        _, histories, target = _move_batch(batch, device)
        parts = teacher(histories, return_parts=True)
        tokens = parts["tokens"]
        future, shared, specific = _teacher_losses(
            tokens,
            parts["shared"],
            parts["specific"],
            heads(tokens),
            target,
        )
        batch_size = int(target.shape[0])
        future_sum += float(future) * batch_size
        shared_sum += float(shared) * batch_size
        specific_sum += float(specific) * batch_size
        samples += batch_size
    if samples == 0:
        raise RuntimeError("C5-V2 Teacher validation dataset is empty")
    future_mean = future_sum / samples
    shared_mean = shared_sum / samples
    specific_mean = specific_sum / samples
    return {
        "validation_future_loss": future_mean,
        "validation_shared_alignment_loss": shared_mean,
        "validation_specific_decorrelation_loss": specific_mean,
        "validation_objective_loss": (
            future_mean
            + shared_weight * shared_mean
            + specific_weight * specific_mean
        ),
    }


def _train_teacher(
    teacher: MultiScaleTemporalTeacher,
    heads: _TeacherFutureHeads,
    dataset: MultiScalePretrainingDataset,
    config: Mapping[str, Any],
    output_dir: Path,
    config_hash: str,
    device: torch.device,
    phase_epoch_callback: Callable[[str, int], None] | None = None,
    validation_dataset: MultiScalePretrainingDataset | None = None,
) -> None:
    pre = config["pretraining"]
    epochs = int(pre["teacher_epochs"])
    last_path = output_dir / "stage1_teacher_last.pt"
    final_path = output_dir / "stage1_teacher_final.pt"
    log_path = output_dir / "stage1_teacher.jsonl"
    # 必须先迁移参数再创建/恢复 optimizer，确保 Adam state 被加载到正确设备。
    teacher.to(device)
    heads.to(device)
    parameters = list(teacher.parameters()) + list(heads.parameters())
    optimizer = torch.optim.Adam(parameters, lr=float(pre["learning_rate"]))
    start_epoch = 0
    early_config = (
        pre.get("early_stopping", {}).get("teacher")
        if validation_dataset is not None
        else None
    )
    if pre.get("early_stopping") is not None and validation_dataset is None:
        raise ValueError("C5 formal Teacher early stopping requires source validation")
    validation_loader = (
        _loader(
            validation_dataset,
            batch_size=int(pre["batch_size"]),
            seed=int(config["run"]["seed"]) + 70001,
            shuffle=False,
            num_workers=int(config["run"].get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        if validation_dataset is not None
        else None
    )
    best_metric = float("inf")
    best_epoch = 0
    bad_epochs = 0
    stopped_early = False
    best_teacher: dict[str, torch.Tensor] | None = None
    best_heads: dict[str, torch.Tensor] | None = None
    if final_path.is_file():
        payload = torch.load(final_path, map_location="cpu", weights_only=False)
        _validate_checkpoint_identity(payload, config_hash, "teacher")
        teacher.load_state_dict(payload["teacher"])
        heads.load_state_dict(payload["future_heads"])
        # 保证恰好在 Teacher/检索两个阶段之间中断时，后续初始化仍可复现。
        engine._restore_rng_state(payload["rng_state"])
        return
    if last_path.is_file():
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        _validate_checkpoint_identity(payload, config_hash, "teacher")
        teacher.load_state_dict(payload["teacher"])
        heads.load_state_dict(payload["future_heads"])
        optimizer.load_state_dict(payload["optimizer"])
        engine._restore_rng_state(payload["rng_state"])
        _repair_phase_log(log_path, payload)
        start_epoch = int(payload["epoch"])
        if early_config is not None:
            best_metric = float(payload["best_metric"])
            best_epoch = int(payload["best_epoch"])
            bad_epochs = int(payload["bad_epochs"])
            stopped_early = bool(payload["stopped_early"])
            best_teacher = payload["best_teacher"]
            best_heads = payload["best_future_heads"]

    shared_weight = float(
        pre["loss_weights"]["teacher_shared_alignment"]
    )
    specific_weight = float(
        pre["loss_weights"]["teacher_specific_decorrelation"]
    )
    for epoch in range(start_epoch + 1, epochs + 1):
        if stopped_early:
            break
        loader = _loader(
            dataset,
            batch_size=int(pre["batch_size"]),
            seed=int(config["run"]["seed"]) + epoch * 17011,
            shuffle=True,
            num_workers=int(config["run"].get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        teacher.train()
        heads.train()
        future_sum = shared_sum = specific_sum = 0.0
        batches = 0
        for batch in loader:
            _, histories, target = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            parts = teacher(histories, return_parts=True)
            tokens = parts["tokens"]
            future, shared, specific = _teacher_losses(
                tokens,
                parts["shared"],
                parts["specific"],
                heads(tokens),
                target,
            )
            loss = (
                future
                + shared_weight * shared
                + specific_weight * specific
            )
            loss.backward()
            optimizer.step()
            future_sum += float(future.detach())
            shared_sum += float(shared.detach())
            specific_sum += float(specific.detach())
            batches += 1
        record: dict[str, Any] = {
            "epoch": epoch,
            "future_loss": future_sum / max(batches, 1),
            "shared_alignment_loss": shared_sum / max(batches, 1),
            "specific_decorrelation_loss": specific_sum / max(batches, 1),
            "batches": batches,
        }
        if early_config is not None:
            if validation_loader is None:
                raise RuntimeError("C5 Teacher validation loader is unavailable")
            validation = _evaluate_teacher_validation(
                teacher,
                heads,
                validation_loader,
                shared_weight,
                specific_weight,
                device,
            )
            record.update(validation)
            eligible = epoch >= int(early_config["min_epochs"])
            improved = bool(
                eligible
                and validation["validation_objective_loss"]
                < best_metric - float(early_config["min_delta"])
            )
            if improved:
                best_metric = validation["validation_objective_loss"]
                best_epoch = epoch
                bad_epochs = 0
                best_teacher = _clone_module_state(teacher)
                best_heads = _clone_module_state(heads)
            elif eligible and best_epoch > 0:
                bad_epochs += 1
            stopped_early = bool(
                best_epoch > 0 and bad_epochs >= int(early_config["patience"])
            )
            record.update(
                {
                    "early_stopping_eligible": eligible,
                    "early_stopping_improved": improved,
                    "early_stopping_bad_epochs": bad_epochs,
                    "early_stopping_stopped": stopped_early,
                    "best_epoch": best_epoch,
                    "best_validation_objective_loss": best_metric,
                }
            )
        payload = {
            "config_hash": config_hash,
            "scales": DEFAULT_SCALES,
            "epoch": epoch,
            "teacher": teacher.state_dict(),
            "future_heads": heads.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng_state": engine._rng_state(),
            "record": record,
        }
        if early_config is not None:
            if best_teacher is None or best_heads is None:
                if epoch >= int(early_config["min_epochs"]):
                    raise RuntimeError("C3 Teacher early stopping has no best state")
            payload.update(
                {
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                    "bad_epochs": bad_epochs,
                    "stopped_early": stopped_early,
                    "best_teacher": best_teacher,
                    "best_future_heads": best_heads,
                }
            )
        engine._atomic_checkpoint(last_path, payload)
        engine._append_jsonl(log_path, payload["record"])
        if phase_epoch_callback is not None:
            phase_epoch_callback("teacher", epoch)
        if stopped_early:
            break
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    if early_config is not None:
        teacher.load_state_dict(payload["best_teacher"])
        heads.load_state_dict(payload["best_future_heads"])
        final_payload = {
            key: value
            for key, value in payload.items()
            if key not in {"best_teacher", "best_future_heads"}
        }
        final_payload["teacher"] = payload["best_teacher"]
        final_payload["future_heads"] = payload["best_future_heads"]
        final_payload["completed_epochs"] = int(payload["epoch"])
        final_payload["selected_epoch"] = int(payload["best_epoch"])
        engine._atomic_checkpoint(final_path, final_payload)
    else:
        engine._atomic_checkpoint(final_path, payload)


@torch.no_grad()
def _initialize_prototypes(
    teacher: MultiScaleTemporalTeacher,
    dataset: MultiScalePretrainingDataset,
    config: Mapping[str, Any],
    output_dir: Path,
    config_hash: str,
    device: torch.device,
) -> torch.Tensor:
    path = output_dir / "stage1_value.pt"
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        _validate_checkpoint_identity(payload, config_hash, "prototype")
        return payload["prototypes"]

    pre = config["pretraining"]
    window_count = min(int(pre["prototype_windows"]), len(dataset))
    if window_count <= 0:
        raise RuntimeError("source pretraining dataset has no prototype windows")
    indices = torch.linspace(0, len(dataset) - 1, steps=window_count).round().long()
    subset = Subset(dataset, indices.tolist())
    loader = _loader(
        subset,
        batch_size=int(pre["batch_size"]),
        seed=int(config["run"]["seed"]),
        shuffle=False,
        num_workers=int(config["run"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    cap = int(pre["prototype_samples_per_scale"])
    per_window = max(1, math.ceil(cap / window_count))
    collected: dict[str, list[torch.Tensor]] = {scale: [] for scale in DEFAULT_SCALES}
    selected_node_indices: list[int] | None = None
    teacher.to(device).eval()
    for batch in loader:
        _, histories, _ = _move_batch(batch, device)
        tokens = teacher(histories)
        batch_windows = next(iter(histories.values())).shape[0]
        take = min(tokens["1h"].shape[1], per_window)
        node_indices = torch.linspace(
            0, tokens["1h"].shape[1] - 1, steps=take, device=device
        ).round().long()
        current_node_indices = node_indices.cpu().tolist()
        if selected_node_indices is None:
            selected_node_indices = current_node_indices
        elif selected_node_indices != current_node_indices:
            raise RuntimeError("prototype node sampling changed across batches")
        for scale in DEFAULT_SCALES:
            selected = tokens[scale].index_select(1, node_indices).flatten(0, 1)
            collected[scale].append(selected.cpu())
        if batch_windows <= 0:
            raise RuntimeError("invalid prototype batch")
    samples = {
        scale: torch.cat(parts, dim=0)[:cap]
        for scale, parts in collected.items()
    }
    discovered = discover_medoid_prototypes(
        samples,
        bank_size=int(config["model"]["kwargs"]["temporal_bank_size"]),
        iterations=int(pre["cluster_iterations"]),
        seed=int(config["run"]["seed"]),
        return_indices=True,
    )
    if not isinstance(discovered, tuple):
        raise RuntimeError("medoid discovery did not return selection evidence")
    prototypes, medoid_indices = discovered
    prototypes = prototypes.cpu()
    engine._atomic_checkpoint(
        path,
        {
            "config_hash": config_hash,
            "scales": DEFAULT_SCALES,
            "prototypes": prototypes,
            "samples_per_scale": {scale: value.shape[0] for scale, value in samples.items()},
            "window_indices": indices.tolist(),
            "node_indices": selected_node_indices or [],
            "medoid_sample_indices": medoid_indices,
            "selection": "uniform time windows and uniform nodes; pooled k-means, token medoids",
        },
    )
    return prototypes


@torch.no_grad()
def _teacher_beta_targets(
    teacher_tokens: Mapping[str, torch.Tensor],
    bank_anchor: torch.Tensor,
    teacher_temperature: float,
) -> torch.Tensor:
    """用固定 medoid anchor 生成稳定的 Teacher prototype distribution。"""
    bank_keys = F.normalize(bank_anchor.mean(dim=2), dim=-1)
    distributions = []
    for index, scale in enumerate(DEFAULT_SCALES):
        query = F.normalize(teacher_tokens[scale].mean(dim=2), dim=-1)
        logits = torch.einsum("bnd,kd->bnk", query, bank_keys[index])
        distributions.append(torch.softmax(logits / teacher_temperature, dim=-1))
    return torch.stack(distributions, dim=2)


def _teacher_scale_errors(
    scale_predictions: Mapping[str, torch.Tensor], target: torch.Tensor
) -> torch.Tensor:
    """返回 Teacher 逐节点、逐 horizon、逐尺度绝对误差 ``[B,N,H,5]``。"""
    target_bnh = target[..., 0].permute(0, 2, 1)
    stacked = torch.stack(
        [scale_predictions[scale] for scale in DEFAULT_SCALES], dim=-1
    )
    if stacked.shape[:3] != target_bnh.shape:
        raise ValueError("Teacher predictions and target shapes differ")
    return (stacked - target_bnh.unsqueeze(-1)).abs()


@torch.no_grad()
def _scale_oracle(
    errors: torch.Tensor,
    temperature: float,
    min_relative_gap: float,
    max_normalized_entropy: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """由 Teacher 误差产生 horizon oracle，并屏蔽尺度不可辨样本。"""
    if errors.ndim != 4 or errors.shape[-1] != len(DEFAULT_SCALES):
        raise ValueError("scale errors must have shape [B,N,H,5]")
    if (
        temperature <= 0
        or min_relative_gap < 0
        or not 0.0 < max_normalized_entropy <= 1.0
    ):
        raise ValueError("invalid scale oracle configuration")
    normalized = errors / errors.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    distribution = torch.softmax(-normalized / temperature, dim=-1)
    best_two = errors.topk(2, dim=-1, largest=False).values
    relative_gap = (best_two[..., 1] - best_two[..., 0]) / best_two[
        ..., 1
    ].abs().clamp_min(1e-6)
    normalized_entropy = _entropy(distribution) / math.log(len(DEFAULT_SCALES))
    confidence_mask = (
        (relative_gap >= min_relative_gap)
        & (normalized_entropy <= max_normalized_entropy)
    )
    return distribution, confidence_mask, relative_gap, normalized_entropy


def _prototype_diversity_loss(bank: torch.Tensor, margin: float) -> torch.Tensor:
    """惩罚同一尺度内高于 margin 的 prototype 余弦相似度。"""
    pooled = F.normalize(bank.mean(dim=2), dim=-1)
    similarity = torch.einsum("skd,sjd->skj", pooled, pooled)
    size = similarity.shape[-1]
    mask = ~torch.eye(size, device=bank.device, dtype=torch.bool)
    return F.relu(similarity[:, mask] - margin).square().mean()



def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)

def _kl_distribution(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    return (
        teacher
        * (teacher.clamp_min(1e-8).log() - student.clamp_min(1e-8).log())
    ).sum(dim=-1).mean()


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape:
        raise ValueError("masked values and mask must have identical shapes")
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _masked_kl_distribution(
    student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    pointwise = (
        teacher
        * (teacher.clamp_min(1e-8).log() - student.clamp_min(1e-8).log())
    ).sum(dim=-1)
    return _masked_mean(pointwise, mask)


@torch.no_grad()
def _evaluate_retrieval_validation(
    model: TSJTC5V2,
    loader: DataLoader,
    adjacency: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    absolute_error = 0.0
    observations = 0
    for batch in loader:
        query, _, target = _move_batch(batch, device)
        prediction = model(query, adjacency, horizon=6)
        absolute_error += float((prediction - target).abs().sum())
        observations += target.numel()
    if observations == 0:
        raise RuntimeError("C5 retrieval validation dataset is empty")
    return absolute_error / observations


def _train_retrieval(
    model: TSJTC5V2,
    teacher: MultiScaleTemporalTeacher,
    heads: _TeacherFutureHeads,
    dataset: MultiScalePretrainingDataset,
    adjacency: torch.Tensor,
    config: Mapping[str, Any],
    output_dir: Path,
    config_hash: str,
    device: torch.device,
    phase_epoch_callback: Callable[[str, int], None] | None = None,
    validation_dataset: MultiScalePretrainingDataset | None = None,
) -> None:
    pre = config["pretraining"]
    epochs = int(pre["retrieval_epochs"])
    last_path = output_dir / "stage2_retrieval_last.pt"
    final_path = output_dir / "stage2_pretrained.pt"
    log_path = output_dir / "stage2_retrieval.jsonl"
    diagnostics_path = output_dir / "stage2_retrieval_diagnostics.jsonl"
    # Stage2 与原 C5 一致：仅 Adam 训练预测/Temporal 参数；不加入任何 Spatial
    # balance/entropy/graph loss，也不执行独立 Spatial Value diversity 更新。
    model.enter_stage2_retrieval()
    model.to(device)
    stage2_named = model.stage2_retrieval_named_parameters(include_value=True)
    stage2_parameter_names = tuple(name for name, _ in stage2_named)
    teacher.to(device).eval()
    heads.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    for parameter in heads.parameters():
        parameter.requires_grad_(False)
    bank_parameter = model.temporal_bank.bank
    ordinary_parameters = [
        parameter
        for _, parameter in model.stage2_retrieval_named_parameters(
            include_value=False
        )
    ]
    optimizer = torch.optim.Adam(
        [
            {"params": ordinary_parameters, "lr": float(pre["learning_rate"])},
            {"params": [bank_parameter], "lr": float(pre["bank_learning_rate"])},
        ]
    )
    bank_anchor = bank_parameter.detach().clone()
    start_epoch = 0
    early_config = (
        pre.get("early_stopping", {}).get("retrieval")
        if validation_dataset is not None
        else None
    )
    if pre.get("early_stopping") is not None and validation_dataset is None:
        raise ValueError("C5-V2 formal retrieval early stopping requires source validation")
    validation_loader = (
        _loader(
            validation_dataset,
            batch_size=int(pre["batch_size"]),
            seed=int(config["run"]["seed"]) + 70003,
            shuffle=False,
            num_workers=int(config["run"].get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        if validation_dataset is not None
        else None
    )
    best_metric = float("inf")
    best_epoch = 0
    bad_epochs = 0
    stopped_early = False
    best_model: dict[str, torch.Tensor] | None = None
    if final_path.is_file():
        payload = torch.load(final_path, map_location="cpu", weights_only=False)
        _validate_checkpoint_identity(payload, config_hash, "pretrained")
        model.load_state_dict(payload["model"])
        model.enter_stage3_transfer()
        return
    if last_path.is_file():
        payload = torch.load(last_path, map_location="cpu", weights_only=False)
        _validate_checkpoint_identity(payload, config_hash, "retrieval")
        model.load_state_dict(payload["model"])
        model.enter_stage2_retrieval()
        bank_anchor = payload["bank_anchor"].to(
            device=device, dtype=bank_parameter.dtype
        )
        optimizer.load_state_dict(payload["optimizer"])
        engine._restore_rng_state(payload["rng_state"])
        _repair_phase_log(log_path, payload)
        _repair_diagnostics_log(diagnostics_path, payload)
        start_epoch = int(payload["epoch"])
        if early_config is not None:
            best_metric = float(payload["best_metric"])
            best_epoch = int(payload["best_epoch"])
            bad_epochs = int(payload["bad_epochs"])
            stopped_early = bool(payload["stopped_early"])
            best_model = payload["best_model"]

    weights = pre["loss_weights"]
    for epoch in range(start_epoch + 1, epochs + 1):
        if stopped_early:
            break
        loader = _loader(
            dataset,
            batch_size=int(pre["batch_size"]),
            seed=int(config["run"]["seed"]) + epoch * 23003,
            shuffle=True,
            num_workers=int(config["run"].get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        model.train()
        sums = {
            name: 0.0
            for name in (
                "forecast",
                "candidate_distillation",
                "candidate_oracle",
                "bank",
                "retrieval",
                "scale",
                "anchor",
                "diversity",
                "oracle_confident_fraction",
                "oracle_relative_gap",
                "oracle_normalized_entropy",
                "student_teacher_top1_agreement",
                "router_gradient_norm",
                "temporal_context_gradient_norm",
                "bank_grad_norm",
                "total",
            )
        }
        batches = 0
        for batch in loader:
            query, histories, target = _move_batch(batch, device)
            with torch.no_grad():
                teacher_tokens = teacher(histories)
                teacher_predictions = heads(teacher_tokens)
                teacher_prediction_stack = torch.stack(
                    [teacher_predictions[scale] for scale in DEFAULT_SCALES],
                    dim=-1,
                )
                teacher_errors = _teacher_scale_errors(
                    teacher_predictions, target
                )
                (
                    target_alpha,
                    oracle_mask,
                    relative_gap,
                    normalized_oracle_entropy,
                ) = _scale_oracle(
                    teacher_errors,
                    float(pre["scale_temperature"]),
                    float(pre["scale_oracle_min_relative_gap"]),
                    float(pre["scale_oracle_max_normalized_entropy"]),
                )
                target_beta = _teacher_beta_targets(
                    teacher_tokens,
                    bank_anchor,
                    float(pre["teacher_temperature"]),
                )
            optimizer.zero_grad(set_to_none=True)
            result = model(query, adjacency, horizon=6, return_aux=True)
            if not isinstance(result, dict):
                raise RuntimeError("C5-V2 retrieval requires auxiliary outputs")
            forecast = F.l1_loss(result["prediction"], target)
            scale_candidates = result["temporal_scale_candidates"][..., 0]
            if scale_candidates.shape != teacher_prediction_stack.shape:
                raise RuntimeError("Student/Teacher horizon-scale candidates differ")
            candidate_distillation = F.smooth_l1_loss(
                scale_candidates, teacher_prediction_stack
            )
            target_bnh = target[..., 0].permute(0, 2, 1)
            candidate_absolute_error = (
                scale_candidates - target_bnh.unsqueeze(-1)
            ).abs()
            candidate_oracle = _masked_mean(
                (candidate_absolute_error * target_alpha).sum(dim=-1),
                oracle_mask,
            )
            bank_loss = candidate_distillation + candidate_oracle
            retrieval_loss = _kl_distribution(
                result["temporal_beta"], target_beta
            )
            scale_loss = _masked_kl_distribution(
                result["temporal_alpha"], target_alpha, oracle_mask
            )
            anchor = F.mse_loss(model.temporal_bank.bank, bank_anchor)
            diversity = _prototype_diversity_loss(
                model.temporal_bank.bank, float(pre["diversity_margin"])
            )
            scale_weight = (
                0.0
                if epoch <= int(pre["scale_warmup_epochs"])
                else float(weights["scale"])
            )
            total = (
                float(weights["forecast"]) * forecast
                + float(weights["bank"]) * bank_loss
                + float(weights["retrieval"]) * retrieval_loss
                + scale_weight * scale_loss
                + float(weights["prototype_anchor"]) * anchor
                + float(weights["diversity"]) * diversity
            )
            total.backward()
            bank_grad_norm = float(
                torch.zeros((), device=device)
                if bank_parameter.grad is None
                else bank_parameter.grad.detach().float().norm()
            )
            router_gradient = model.temporal_bank.learned_scale_keys.grad
            context_gradient = model.temporal_bank.time_query_projection.weight.grad
            router_gradient_norm = float(
                torch.zeros((), device=device)
                if router_gradient is None
                else router_gradient.detach().float().norm()
            )
            temporal_context_gradient_norm = float(
                torch.zeros((), device=device)
                if context_gradient is None
                else context_gradient.detach().float().norm()
            )
            top1_agreement = (
                result["temporal_alpha"].argmax(dim=-1)
                == target_alpha.argmax(dim=-1)
            )
            student_teacher_top1_agreement = _masked_mean(
                top1_agreement.float(), oracle_mask
            )
            optimizer.step()
            values = {
                "forecast": forecast,
                "candidate_distillation": candidate_distillation,
                "candidate_oracle": candidate_oracle,
                "bank": bank_loss,
                "retrieval": retrieval_loss,
                "scale": scale_loss,
                "anchor": anchor,
                "diversity": diversity,
                "oracle_confident_fraction": oracle_mask.float().mean(),
                "oracle_relative_gap": relative_gap.mean(),
                "oracle_normalized_entropy": normalized_oracle_entropy.mean(),
                "student_teacher_top1_agreement": student_teacher_top1_agreement,
                "router_gradient_norm": router_gradient_norm,
                "temporal_context_gradient_norm": temporal_context_gradient_norm,
                "bank_grad_norm": bank_grad_norm,
                "total": total,
            }
            for name, value in values.items():
                sums[name] += (
                    float(value.detach())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )
            batches += 1
        record: dict[str, Any] = {
            "epoch": epoch,
            **{name: value / max(batches, 1) for name, value in sums.items()},
            "batches": batches,
        }
        if early_config is not None:
            if validation_loader is None:
                raise RuntimeError("C5-V2 retrieval validation loader is unavailable")
            validation_mae = _evaluate_retrieval_validation(
                model, validation_loader, adjacency, device
            )
            record["validation_forecast_mae"] = validation_mae
            eligible = epoch >= int(early_config["min_epochs"])
            improved = bool(
                eligible
                and validation_mae
                < best_metric - float(early_config["min_delta"])
            )
            if improved:
                best_metric = validation_mae
                best_epoch = epoch
                bad_epochs = 0
                best_model = _clone_module_state(model)
            elif eligible and best_epoch > 0:
                bad_epochs += 1
            stopped_early = bool(
                best_epoch > 0 and bad_epochs >= int(early_config["patience"])
            )
            record.update(
                {
                    "early_stopping_eligible": eligible,
                    "early_stopping_improved": improved,
                    "early_stopping_bad_epochs": bad_epochs,
                    "early_stopping_stopped": stopped_early,
                    "best_epoch": best_epoch,
                    "best_validation_forecast_mae": best_metric,
                }
            )
        temporal_alpha = result["temporal_alpha"].detach()
        temporal_beta = result["temporal_beta"].detach()
        temporal_cross = result["temporal_cross_attention"].detach()
        spatial_alpha = result["spatial_alpha"].detach()
        alpha_load_by_horizon = temporal_alpha.mean(dim=(0, 1))
        mask_float = oracle_mask.float()
        oracle_load_by_horizon = (
            target_alpha * mask_float.unsqueeze(-1)
        ).sum(dim=(0, 1)) / mask_float.sum(dim=(0, 1)).clamp_min(1.0).unsqueeze(-1)
        agreement_by_horizon = (
            top1_agreement.float() * mask_float
        ).sum(dim=(0, 1)) / mask_float.sum(dim=(0, 1)).clamp_min(1.0)
        candidate_mae_by_horizon_scale = candidate_absolute_error.mean(
            dim=(0, 1)
        )
        teacher_mae_by_horizon_scale = teacher_errors.mean(dim=(0, 1))
        actual_mixture = (temporal_alpha * scale_candidates).sum(dim=-1)
        uniform_mixture = scale_candidates.mean(dim=-1)
        shuffled_mixture = (
            temporal_alpha.roll(shifts=1, dims=2) * scale_candidates
        ).sum(dim=-1)
        diagnostics_record = {
            "epoch": epoch,
            "record_kind": "stage2_retrieval_diagnostics",
            "routes": {
                "alpha_entropy_by_horizon": _entropy(temporal_alpha)
                .mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "alpha_load_by_horizon": alpha_load_by_horizon.cpu().tolist(),
                "alpha_max_probability_by_horizon": temporal_alpha.max(dim=-1)
                .values.mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "oracle_load_by_horizon": oracle_load_by_horizon.cpu().tolist(),
                "oracle_confident_fraction_by_horizon": oracle_mask.float()
                .mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "oracle_relative_gap_by_horizon": relative_gap
                .mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "oracle_normalized_entropy_by_horizon": normalized_oracle_entropy
                .mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "student_teacher_top1_agreement_by_horizon": agreement_by_horizon
                .cpu()
                .tolist(),
                "candidate_mae_by_horizon_scale": candidate_mae_by_horizon_scale
                .detach()
                .cpu()
                .tolist(),
                "teacher_mae_by_horizon_scale": teacher_mae_by_horizon_scale
                .cpu()
                .tolist(),
                "uniform_alpha_prediction_delta_rms": float(
                    (actual_mixture - uniform_mixture)
                    .float()
                    .square()
                    .mean()
                    .sqrt()
                ),
                "horizon_shuffled_alpha_prediction_delta_rms": float(
                    (actual_mixture - shuffled_mixture)
                    .float()
                    .square()
                    .mean()
                    .sqrt()
                ),
                "router_gradient_norm": record["router_gradient_norm"],
                "temporal_context_gradient_norm": record[
                    "temporal_context_gradient_norm"
                ],
                "beta_entropy_by_scale": _entropy(temporal_beta)
                .mean(dim=(0, 1))
                .cpu()
                .tolist(),
                "cross_attention_entropy": float(_entropy(temporal_cross).mean()),
                "router_temperature": float(
                    result["temporal_router_temperature"].detach()
                ),
                "fusion_role": "horizon_conditioned_unavoidable_mixture",
            },
            "spatial": {
                "alpha_entropy": float(_entropy(spatial_alpha).mean()),
                "alpha_max_probability": float(
                    spatial_alpha.max(dim=-1).values.mean()
                ),
                "stage2_regularization": "none_original_c5_semantics",
                "value_diversity_update": "none_original_c5_semantics",
            },
            "joint": {
                "spatial_prompt_gate": float(result["spatial_prompt_gate"]),
                "temporal_prompt_gate": float(result["temporal_prompt_gate"]),
                "stage2_forward": "full_model_horizon_router_alignment",
            },
            "temporal_value": {
                "changed_elements_from_medoid": int(
                    torch.count_nonzero(bank_parameter.detach() != bank_anchor)
                ),
                "gradient_norm": record["bank_grad_norm"],
            },
            "stage2_parameter_names": list(stage2_parameter_names),
        }
        payload = {
            "config_hash": config_hash,
            "scales": DEFAULT_SCALES,
            "epoch": epoch,
            "model": model.state_dict(),
            "bank_anchor": bank_anchor,
            "optimizer": optimizer.state_dict(),
            "rng_state": engine._rng_state(),
            "record": record,
            "diagnostics_record": diagnostics_record,
            "stage2_parameter_names": stage2_parameter_names,
            "stage2_spatial_regularization": False,
            "stage2_spatial_value_diversity_update": False,
        }
        if early_config is not None:
            if best_model is None and epoch >= int(early_config["min_epochs"]):
                raise RuntimeError("C5-V2 retrieval early stopping has no best state")
            payload.update(
                {
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                    "bad_epochs": bad_epochs,
                    "stopped_early": stopped_early,
                    "best_model": best_model,
                }
            )
        engine._atomic_checkpoint(last_path, payload)
        engine._append_jsonl(log_path, payload["record"])
        engine._append_jsonl(diagnostics_path, diagnostics_record)
        if phase_epoch_callback is not None:
            phase_epoch_callback("retrieval", epoch)
        if stopped_early:
            break
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    if early_config is not None:
        model.load_state_dict(payload["best_model"])
    model.enter_stage3_transfer()
    final_payload = {
        key: value
        for key, value in payload.items()
        if key not in {"best_model"}
    }
    final_payload["model"] = model.state_dict()
    final_payload["temporal_bank_frozen_for_formal_training"] = True
    final_payload["stage2_parameter_names"] = stage2_parameter_names
    if early_config is not None:
        final_payload["completed_epochs"] = int(payload["epoch"])
        final_payload["selected_epoch"] = int(payload["best_epoch"])
    engine._atomic_checkpoint(final_path, final_payload)


def pretrain_source_model(
    model: TSJTC5V2,
    source_city: str,
    source_dataset: Any,
    source_adjacency: torch.Tensor,
    config: Mapping[str, Any],
    output_dir: Path,
    config_hash: str,
    device: torch.device,
    phase_epoch_callback: Callable[[str, int], None] | None = None,
    source_validation_dataset: Any | None = None,
) -> Path:
    """完成或恢复 C5 源域预训练，并把 ``model`` 恢复到 pretrained 权重。"""
    complete_path = output_dir / "pretraining.json"
    dataset = _make_dataset(source_dataset, source_city)
    validation_dataset = (
        _make_dataset(source_validation_dataset, source_city)
        if source_validation_dataset is not None
        else None
    )
    kwargs = config["model"]["kwargs"]
    teacher = MultiScaleTemporalTeacher(
        input_dim=int(kwargs["input_dim"]),
        temporal_dim=int(kwargs["temporal_bank_dim"]),
        bank_tokens=int(kwargs["temporal_bank_tokens"]),
        heads=int(config["pretraining"]["teacher_heads"]),
        layers=int(config["pretraining"]["teacher_layers"]),
        dropout=float(kwargs["dropout"]),
    )
    heads = _TeacherFutureHeads(int(kwargs["temporal_bank_dim"]), horizon=6)
    _train_teacher(
        teacher,
        heads,
        dataset,
        config,
        output_dir,
        config_hash,
        device,
        phase_epoch_callback,
        validation_dataset,
    )
    prototypes = _initialize_prototypes(
        teacher, dataset, config, output_dir, config_hash, device
    )
    model.temporal_bank.load_prototypes(prototypes)
    model.enter_stage3_transfer()
    _train_retrieval(
        model,
        teacher,
        heads,
        dataset,
        source_adjacency,
        config,
        output_dir,
        config_hash,
        device,
        phase_epoch_callback,
        validation_dataset,
    )
    pretrained = output_dir / "stage2_pretrained.pt"
    payload = torch.load(pretrained, map_location="cpu", weights_only=False)
    _validate_checkpoint_identity(payload, config_hash, "pretrained")
    model.load_state_dict(payload["model"])
    model.enter_stage3_transfer()
    engine._restore_rng_state(payload["rng_state"])
    if not complete_path.is_file():
        summary: dict[str, Any] = {
            "config_hash": config_hash,
            "source_city": source_city,
            "teacher_epochs": int(config["pretraining"]["teacher_epochs"]),
            "retrieval_epochs": int(config["pretraining"]["retrieval_epochs"]),
            "source_windows": len(dataset),
            "prototype_refinement": {
                "trainable_during_retrieval": True,
                "learning_rate": float(
                    config["pretraining"]["bank_learning_rate"]
                ),
                "teacher_distribution_anchor": "fixed medoid prototypes",
                "regularizers": ["medoid_anchor", "prototype_diversity"],
            },
            "scales": list(DEFAULT_SCALES),
            "scale_oracle": (
                "teacher per-node per-horizon five-scale MAE; relative-gap masked"
            ),
            "temporal_bank_frozen_for_formal_training": True,
            "retrieval_adapter_trainable_in_stage3": True,
            "stage2_forward": "full_model_horizon_router_alignment",
            "spatial_prompt_trained_during_retrieval": True,
            "stage2_parameter_names": list(payload["stage2_parameter_names"]),
            "stage2_spatial_alignment": {
                "data": "source_train_only",
                "task_optimizer": "Adam",
                "route_regularizers": [],
                "value_diversity_update": "none",
                "semantics": "original_c5",
                "npm_node_weighting": False,
                "target_gradient_protection": False,
                "multi_horizon_tsb": False,
            },
            "target_data_access": False,
            "pretrained_checkpoint": str(pretrained),
        }
        if validation_dataset is not None:
            summary["source_validation_windows"] = len(validation_dataset)
            teacher_payload = torch.load(
                output_dir / "stage1_teacher_final.pt",
                map_location="cpu",
                weights_only=False,
            )
            _validate_checkpoint_identity(
                teacher_payload, config_hash, "teacher"
            )
            summary["early_stopping"] = {
                "teacher": {
                    "completed_epochs": int(teacher_payload["completed_epochs"]),
                    "selected_epoch": int(teacher_payload["selected_epoch"]),
                    "best_validation_objective_loss": float(
                        teacher_payload["best_metric"]
                    ),
                    **dict(config["pretraining"]["early_stopping"]["teacher"]),
                },
                "retrieval": {
                    "completed_epochs": int(payload["completed_epochs"]),
                    "selected_epoch": int(payload["selected_epoch"]),
                    "best_validation_forecast_mae": float(payload["best_metric"]),
                    **dict(config["pretraining"]["early_stopping"]["retrieval"]),
                },
            }
        engine._atomic_json(
            complete_path,
            summary,
        )
    return pretrained


__all__ = ["pretrain_source_model"]
