"""Router 节点筛选、Target Gradient Memory 与安全源梯度缩放。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch
import torch.nn.functional as F


def weighted_node_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    node_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回加权与未加权节点 L1；权重路径始终 stop-gradient。"""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction/target must share shape [B,H,N,C]")
    node_loss = (prediction - target).abs().mean(dim=(1, 3))
    unweighted = node_loss.mean()
    if node_weights is None:
        return unweighted, unweighted
    if node_weights.shape != node_loss.shape:
        raise ValueError("node weights must have shape [B,N]")
    weights = node_weights.detach().to(device=node_loss.device, dtype=node_loss.dtype)
    weighted = (weights * node_loss).sum() / weights.sum().clamp_min(1e-12)
    return weighted, unweighted


def prompt_node_weights(
    source_alpha: torch.Tensor,
    target_alpha: torch.Tensor,
    expert_values: Sequence[torch.Tensor],
    config: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """用共享 Prompt Value 几何计算每个源节点对目标节点集合的权重。"""
    if source_alpha.ndim != 3 or target_alpha.ndim != 3:
        raise ValueError("source/target router alpha must have shape [B,N,K]")
    if source_alpha.shape[-1] != target_alpha.shape[-1]:
        raise ValueError("source/target router expert counts differ")
    if len(expert_values) != source_alpha.shape[-1] or not expert_values:
        raise ValueError("expert Value count does not match router alpha")
    values = torch.stack(tuple(expert_values)).detach().flatten(1).float()
    if values.shape[0] != source_alpha.shape[-1]:
        raise ValueError("stacked expert Value shape does not match router alpha")
    if not torch.isfinite(values).all():
        raise RuntimeError("non-finite Prompt Value entered node routing")

    source = source_alpha.detach().float() @ values
    target = target_alpha.detach().float() @ values
    source = F.normalize(source.flatten(0, 1), dim=-1, eps=1e-12)
    target = F.normalize(target.flatten(0, 1), dim=-1, eps=1e-12)
    if target.shape[0] <= 0 or source.shape[0] <= 0:
        raise ValueError("node routing requires non-empty source and target sets")

    ratio = float(config["topk_ratio"])
    topk_min = int(config["topk_min"])
    topk_max = int(config["topk_max"])
    chunk_size = int(config["similarity_chunk_size"])
    if not 0 < ratio <= 1 or topk_min <= 0 or topk_max < topk_min or chunk_size <= 0:
        raise ValueError("invalid node-gradient routing Top-k configuration")
    requested = int(math.floor(ratio * target.shape[0] + 0.5))
    topk = min(target.shape[0], max(topk_min, min(topk_max, requested)))
    utilities = []
    for start in range(0, source.shape[0], chunk_size):
        similarity = source[start : start + chunk_size] @ target.T
        utilities.append(similarity.topk(topk, dim=-1).values.mean(dim=-1))
    utility = torch.cat(utilities).reshape(source_alpha.shape[:2])

    temperature = float(config["gate_temperature"])
    threshold = float(config["similarity_threshold"])
    minimum = float(config["minimum_weight"])
    eps = float(config["eps"])
    if temperature <= 0 or not 0 <= minimum <= 1 or eps <= 0:
        raise ValueError("invalid node-gradient routing gate configuration")
    gate = torch.sigmoid((utility - threshold) / temperature)
    raw_weight = minimum + (1.0 - minimum) * gate
    weight = raw_weight / raw_weight.mean().clamp_min(eps)
    weight = weight.to(device=source_alpha.device, dtype=source_alpha.dtype).detach()
    if not torch.isfinite(weight).all():
        raise RuntimeError("non-finite source node weights")

    def stats(prefix: str, tensor: torch.Tensor) -> dict[str, float]:
        tensor = tensor.detach().float()
        return {
            f"{prefix}_mean": float(tensor.mean()),
            f"{prefix}_min": float(tensor.min()),
            f"{prefix}_max": float(tensor.max()),
            f"{prefix}_std": float(tensor.std(unbiased=False)),
        }

    diagnostics = {
        **stats("node_utility", utility),
        **stats("node_weight", weight),
        "effective_source_node_ratio": float((gate >= 0.5).float().mean()),
        "actual_topk": float(topk),
        "source_node_count": float(source.shape[0]),
        "target_reference_count": float(target.shape[0]),
    }
    return weight, diagnostics


def initialize_target_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
) -> None:
    """在参数所在设备上建立零 memory；已有合法状态时不重置。"""
    if hasattr(model, "_target_gradient_memory"):
        validate_target_gradient_memory(model, parameters)
        return
    model._target_gradient_memory = tuple(
        torch.zeros_like(parameter, memory_format=torch.preserve_format)
        for parameter in parameters
    )
    model._target_gradient_memory_steps = 0


def validate_target_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
) -> None:
    memory = getattr(model, "_target_gradient_memory", None)
    steps = getattr(model, "_target_gradient_memory_steps", None)
    if not isinstance(memory, tuple) or len(memory) != len(parameters):
        raise RuntimeError("Target Gradient Memory parameter count mismatch")
    if not isinstance(steps, int) or steps < 0:
        raise RuntimeError("Target Gradient Memory step is invalid")
    for index, (value, parameter) in enumerate(zip(memory, parameters)):
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != parameter.shape
            or value.device != parameter.device
            or value.dtype != parameter.dtype
            or not torch.isfinite(value).all()
        ):
            raise RuntimeError(f"Target Gradient Memory tensor {index} is invalid")


@torch.no_grad()
def update_target_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    target_gradients: Sequence[torch.Tensor | None],
    decay: float,
) -> dict[str, float]:
    """用当前目标梯度初始化或 EMA 更新跨 batch memory。"""
    if not 0 <= decay < 1:
        raise ValueError("target_gradient_memory_decay must be in [0,1)")
    if len(parameters) != len(target_gradients):
        raise ValueError("target gradient tuple length does not match parameters")
    initialize_target_gradient_memory(model, parameters)
    memory = model._target_gradient_memory
    first = model._target_gradient_memory_steps == 0
    for index, (stored, gradient) in enumerate(zip(memory, target_gradients)):
        current = torch.zeros_like(stored) if gradient is None else gradient.detach()
        if not torch.isfinite(current).all():
            raise RuntimeError(f"non-finite target gradient for memory at index {index}")
        if first:
            stored.copy_(current)
        else:
            stored.mul_(decay).add_(current, alpha=1.0 - decay)
    model._target_gradient_memory_steps += 1
    validate_target_gradient_memory(model, parameters)
    return {
        "target_gradient_memory_norm": gradient_tuple_norm(memory),
        "target_gradient_memory_step": float(model._target_gradient_memory_steps),
    }


def export_target_gradient_memory(model: torch.nn.Module) -> dict[str, Any]:
    memory = getattr(model, "_target_gradient_memory", None)
    steps = getattr(model, "_target_gradient_memory_steps", None)
    if not isinstance(memory, tuple) or not isinstance(steps, int):
        raise RuntimeError("Target Gradient Memory is not initialized")
    return {
        "steps": steps,
        "tensors": tuple(value.detach().cpu().clone() for value in memory),
    }


def restore_target_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    payload: Any,
) -> None:
    if not isinstance(payload, Mapping):
        raise RuntimeError("Stage 3 checkpoint lacks Target Gradient Memory")
    tensors = payload.get("tensors")
    steps = payload.get("steps")
    if not isinstance(tensors, (list, tuple)) or len(tensors) != len(parameters):
        raise RuntimeError("checkpoint Target Gradient Memory count mismatch")
    if not isinstance(steps, int) or steps < 0:
        raise RuntimeError("checkpoint Target Gradient Memory step is invalid")
    restored = []
    for index, (value, parameter) in enumerate(zip(tensors, parameters)):
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise RuntimeError(f"checkpoint Target Gradient Memory tensor {index} mismatch")
        restored.append(value.to(device=parameter.device, dtype=parameter.dtype).clone())
    model._target_gradient_memory = tuple(restored)
    model._target_gradient_memory_steps = steps
    validate_target_gradient_memory(model, parameters)


def gradient_tuple_dot(
    left: Sequence[torch.Tensor | None],
    right: Sequence[torch.Tensor | None],
) -> float:
    if len(left) != len(right):
        raise ValueError("gradient tuple lengths differ")
    value = 0.0
    for lhs, rhs in zip(left, right):
        if lhs is not None and rhs is not None:
            value += float(torch.dot(lhs.detach().reshape(-1).double(), rhs.detach().reshape(-1).double()))
    if not math.isfinite(value):
        raise RuntimeError("non-finite gradient tuple dot product")
    return value


def gradient_tuple_norm(values: Sequence[torch.Tensor | None]) -> float:
    squared = gradient_tuple_dot(values, values)
    return math.sqrt(max(0.0, squared))


def target_safe_source_scale(
    memory: Sequence[torch.Tensor | None],
    target_gradients: Sequence[torch.Tensor | None],
    filtered_source_gradients: Sequence[torch.Tensor | None],
    *,
    gamma_target: float,
    gamma_source: float,
    safety_budget: float,
    eps: float,
) -> dict[str, float]:
    """限制 source 更新消耗的 target-memory 一阶下降裕量。"""
    if gamma_target <= 0 or gamma_source < 0:
        raise ValueError("invalid target/source learning rates")
    if not 0 <= safety_budget < 1 or eps <= 0:
        raise ValueError("invalid target-safe source scaling configuration")
    target_dot = gradient_tuple_dot(memory, target_gradients)
    source_dot = gradient_tuple_dot(memory, filtered_source_gradients)
    if source_dot >= 0:
        scale = 1.0
    elif target_dot > 0 and gamma_source > 0:
        scale = min(
            1.0,
            max(
                0.0,
                safety_budget * gamma_target * target_dot
                / (gamma_source * (-source_dot) + eps),
            ),
        )
    else:
        scale = 0.0
    before = gamma_target * target_dot + gamma_source * source_dot
    after = gamma_target * target_dot + gamma_source * scale * source_dot
    lower_bound = (
        (1.0 - safety_budget) * gamma_target * target_dot
        if target_dot > 0
        else gamma_target * target_dot
    )
    tolerance = 1e-10 * max(1.0, abs(after), abs(lower_bound))
    if source_dot < 0 and target_dot > 0 and after + tolerance < lower_bound:
        raise RuntimeError("target-safe source scaling violated its safety bound")
    return {
        "target_memory_target_dot": target_dot,
        "target_memory_source_dot": source_dot,
        "target_safe_source_scale": scale,
        "target_safe_scaled": float(scale < 1.0),
        "memory_task_update_dot_before_scaling": before,
        "memory_task_update_dot_after_scaling": after,
        "memory_task_update_dot_lower_bound": lower_bound,
    }


__all__ = [
    "export_target_gradient_memory",
    "gradient_tuple_dot",
    "gradient_tuple_norm",
    "initialize_target_gradient_memory",
    "prompt_node_weights",
    "restore_target_gradient_memory",
    "target_safe_source_scale",
    "update_target_gradient_memory",
    "validate_target_gradient_memory",
    "weighted_node_l1",
]
