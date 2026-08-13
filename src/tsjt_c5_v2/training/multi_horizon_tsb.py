"""C5-v2 多预测步梯度记忆与确定性联合 TSB 投影。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Optional

import torch


GradientTuple = tuple[Optional[torch.Tensor], ...]


def _canonical_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(horizon) for horizon in horizons)
    if not result or len(set(result)) != len(result) or any(horizon <= 0 for horizon in result):
        raise ValueError("protected horizons must be unique positive integers")
    if result != tuple(sorted(result)):
        raise ValueError("protected horizons must use stable ascending order")
    return result


def initialize_horizon_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    horizons: Sequence[int],
) -> None:
    """建立逐 horizon EMA；已有状态时只校验，不允许静默重置。"""
    horizon_tuple = _canonical_horizons(horizons)
    if hasattr(model, "_horizon_gradient_memory"):
        validate_horizon_gradient_memory(model, parameters, horizon_tuple)
        return
    model._horizon_gradient_memory_horizons = horizon_tuple
    model._horizon_gradient_memory = {
        horizon: tuple(
            torch.zeros_like(parameter, memory_format=torch.preserve_format)
            for parameter in parameters
        )
        for horizon in horizon_tuple
    }
    model._horizon_gradient_memory_steps = 0


def validate_horizon_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    horizons: Sequence[int],
) -> None:
    horizon_tuple = _canonical_horizons(horizons)
    stored_horizons = getattr(model, "_horizon_gradient_memory_horizons", None)
    memory = getattr(model, "_horizon_gradient_memory", None)
    steps = getattr(model, "_horizon_gradient_memory_steps", None)
    if stored_horizons != horizon_tuple:
        raise RuntimeError("Horizon Gradient Memory horizon identity mismatch")
    if not isinstance(memory, dict) or tuple(memory) != horizon_tuple:
        raise RuntimeError("Horizon Gradient Memory mapping mismatch")
    if not isinstance(steps, int) or steps < 0:
        raise RuntimeError("Horizon Gradient Memory step is invalid")
    for horizon in horizon_tuple:
        values = memory[horizon]
        if not isinstance(values, tuple) or len(values) != len(parameters):
            raise RuntimeError(
                f"Horizon Gradient Memory h={horizon} parameter count mismatch"
            )
        for index, (value, parameter) in enumerate(zip(values, parameters)):
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != parameter.shape
                or value.device != parameter.device
                or value.dtype != parameter.dtype
                or not torch.isfinite(value).all()
            ):
                raise RuntimeError(
                    f"Horizon Gradient Memory h={horizon} tensor {index} is invalid"
                )


@torch.no_grad()
def update_horizon_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    horizon_gradients: Mapping[int, Sequence[torch.Tensor | None]],
    *,
    horizons: Sequence[int],
    decay: float,
) -> dict[str, Any]:
    """用当前逐 horizon target gradient 同步初始化或 EMA 更新。"""
    horizon_tuple = _canonical_horizons(horizons)
    if not 0 <= decay < 1:
        raise ValueError("multi-horizon memory_decay must be in [0,1)")
    if tuple(horizon_gradients) != horizon_tuple:
        raise ValueError("horizon gradient mapping order/identity mismatch")
    initialize_horizon_gradient_memory(model, parameters, horizon_tuple)
    first = model._horizon_gradient_memory_steps == 0
    norms: dict[str, float] = {}
    for horizon in horizon_tuple:
        gradients = horizon_gradients[horizon]
        if len(gradients) != len(parameters):
            raise ValueError(f"h={horizon} gradient count does not match parameters")
        for index, (stored, gradient) in enumerate(
            zip(model._horizon_gradient_memory[horizon], gradients)
        ):
            current = torch.zeros_like(stored) if gradient is None else gradient.detach()
            if not torch.isfinite(current).all():
                raise RuntimeError(
                    f"non-finite h={horizon} target gradient at index {index}"
                )
            if first:
                stored.copy_(current)
            else:
                stored.mul_(decay).add_(current, alpha=1.0 - decay)
        squared = sum(
            float(value.detach().double().square().sum())
            for value in model._horizon_gradient_memory[horizon]
        )
        norms[str(horizon)] = math.sqrt(squared)
    model._horizon_gradient_memory_steps += 1
    validate_horizon_gradient_memory(model, parameters, horizon_tuple)
    return {
        "horizon_gradient_memory_step": float(model._horizon_gradient_memory_steps),
        "horizon_gradient_memory_norms": norms,
    }


def export_horizon_gradient_memory(model: torch.nn.Module) -> dict[str, Any]:
    horizons = getattr(model, "_horizon_gradient_memory_horizons", None)
    memory = getattr(model, "_horizon_gradient_memory", None)
    steps = getattr(model, "_horizon_gradient_memory_steps", None)
    if not isinstance(horizons, tuple) or not isinstance(memory, dict) or not isinstance(steps, int):
        raise RuntimeError("Horizon Gradient Memory is not initialized")
    return {
        "horizons": horizons,
        "steps": steps,
        "tensors": {
            str(horizon): tuple(value.detach().cpu().clone() for value in memory[horizon])
            for horizon in horizons
        },
    }


def restore_horizon_gradient_memory(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    payload: Any,
    *,
    horizons: Sequence[int],
) -> None:
    horizon_tuple = _canonical_horizons(horizons)
    if not isinstance(payload, Mapping):
        raise RuntimeError("Stage 3 checkpoint lacks Horizon Gradient Memory")
    if tuple(payload.get("horizons", ())) != horizon_tuple:
        raise RuntimeError("checkpoint Horizon Gradient Memory horizons mismatch")
    steps = payload.get("steps")
    tensors = payload.get("tensors")
    if not isinstance(steps, int) or steps < 0 or not isinstance(tensors, Mapping):
        raise RuntimeError("checkpoint Horizon Gradient Memory state is invalid")
    restored: dict[int, tuple[torch.Tensor, ...]] = {}
    for horizon in horizon_tuple:
        values = tensors.get(str(horizon))
        if not isinstance(values, (list, tuple)) or len(values) != len(parameters):
            raise RuntimeError(
                f"checkpoint Horizon Gradient Memory h={horizon} count mismatch"
            )
        restored_values: list[torch.Tensor] = []
        for index, (value, parameter) in enumerate(zip(values, parameters)):
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                raise RuntimeError(
                    f"checkpoint Horizon Gradient Memory h={horizon} tensor {index} mismatch"
                )
            restored_values.append(
                value.to(device=parameter.device, dtype=parameter.dtype).clone()
            )
        restored[horizon] = tuple(restored_values)
    model._horizon_gradient_memory_horizons = horizon_tuple
    model._horizon_gradient_memory = restored
    model._horizon_gradient_memory_steps = steps
    validate_horizon_gradient_memory(model, parameters, horizon_tuple)


def _effective_tolerance(
    dtype: torch.dtype, configured: float, source_norm: float, lower_norm: float
) -> float:
    if configured <= 0:
        raise ValueError("feasibility_tolerance must be positive")
    if dtype.is_floating_point:
        rounding = 32.0 * torch.finfo(dtype).eps * max(1.0, source_norm, lower_norm)
    else:
        rounding = 0.0
    return max(float(configured), rounding)


def _project_halfspace_intersection(
    source: torch.Tensor,
    normals: Sequence[torch.Tensor],
    lower_bounds: Sequence[float],
    *,
    feasibility_tolerance: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """精确枚举小规模 active sets，投影到线性半空间交集。"""
    if len(normals) != len(lower_bounds) or not normals:
        raise ValueError("projection requires matching non-empty constraints")
    source_double = source.detach().reshape(-1).double()
    matrix = torch.stack(
        [normal.detach().reshape(-1).double() for normal in normals], dim=0
    )
    lower = torch.tensor(
        tuple(float(value) for value in lower_bounds),
        device=source.device,
        dtype=torch.float64,
    )
    if matrix.shape[1] != source_double.numel():
        raise ValueError("constraint normal shape does not match source gradient")
    if not torch.isfinite(matrix).all() or not torch.isfinite(lower).all():
        raise RuntimeError("non-finite multi-horizon projection constraint")
    tolerance = _effective_tolerance(
        source.dtype,
        feasibility_tolerance,
        float(source_double.norm()),
        float(lower.norm()),
    )
    before = matrix @ source_double
    if bool(torch.all(before >= lower - tolerance)):
        active = (before - lower).abs() <= tolerance
        return source.detach(), {
            "active": active,
            "before": before,
            "after": before,
            "lower": lower,
            "max_violation": float(torch.relu(lower - before).max()),
            "correction_norm": 0.0,
        }

    constraint_count = matrix.shape[0]
    gram = matrix @ matrix.T
    mask_ids = torch.arange(
        1, 1 << constraint_count, device=source.device, dtype=torch.long
    )
    bit_ids = torch.arange(
        constraint_count, device=source.device, dtype=torch.long
    )
    masks = ((mask_ids[:, None] >> bit_ids[None, :]) & 1).bool()
    mask_values = masks.double()
    masked_grams = (
        gram.unsqueeze(0)
        * mask_values.unsqueeze(2)
        * mask_values.unsqueeze(1)
        + torch.diag_embed((~masks).double())
    )
    rhs = lower - before
    batched_rhs = mask_values * rhs.unsqueeze(0)
    multipliers = (
        torch.linalg.pinv(masked_grams, hermitian=True)
        @ batched_rhs.unsqueeze(-1)
    ).squeeze(-1)
    multipliers = multipliers * mask_values
    candidate_values = before.unsqueeze(0) + multipliers @ gram.T
    finite = torch.isfinite(multipliers).all(dim=1)
    dual_feasible = ((multipliers >= -tolerance) | ~masks).all(dim=1)
    primal_feasible = (candidate_values >= lower.unsqueeze(0) - tolerance).all(
        dim=1
    )
    active_equalities = (
        ((candidate_values - lower.unsqueeze(0)).abs() <= tolerance) | ~masks
    ).all(dim=1)
    distances = torch.einsum("bi,ij,bj->b", multipliers, gram, multipliers)
    valid = finite & dual_feasible & primal_feasible & active_equalities
    distances = torch.where(
        valid,
        distances.clamp_min(0.0),
        torch.full_like(distances, float("inf")),
    )
    best_index = int(distances.argmin())
    best_distance = float(distances[best_index])
    if not math.isfinite(best_distance):
        raise RuntimeError(
            "exact multi-horizon active-set projection found no feasible candidate"
        )
    best_multipliers = multipliers[best_index]
    best = source_double + matrix.T @ best_multipliers
    best_active = masks[best_index] & (best_multipliers > tolerance)
    projected = best.reshape_as(source).to(dtype=source.dtype)
    after = matrix @ projected.detach().reshape(-1).double()
    violation = torch.relu(lower - after)
    if float(violation.max()) > tolerance:
        raise RuntimeError("multi-horizon projection violated a primal constraint")
    return projected, {
        "active": best_active,
        "before": before,
        "after": after,
        "lower": lower,
        "max_violation": float(violation.max()),
        "correction_norm": math.sqrt(max(0.0, best_distance)),
    }


def project_source_gradients(
    parameters: Sequence[torch.nn.Parameter],
    target_gradients: Sequence[torch.Tensor | None],
    source_gradients: Sequence[torch.Tensor | None],
    horizon_memory: Mapping[int, Sequence[torch.Tensor]],
    *,
    horizons: Sequence[int],
    gamma_target: float,
    gamma_source: float,
    horizon_safety_budget: float,
    eps: float,
    feasibility_tolerance: float,
) -> tuple[GradientTuple, dict[str, Any]]:
    """逐参数块联合执行 aggregate 硬约束与多 horizon 预算约束。"""
    horizon_tuple = _canonical_horizons(horizons)
    if len(parameters) != len(target_gradients) or len(parameters) != len(source_gradients):
        raise ValueError("gradient tuple length does not match parameters")
    if tuple(horizon_memory) != horizon_tuple:
        raise ValueError("Horizon Gradient Memory identity/order mismatch")
    if gamma_target <= 0 or gamma_source <= 0:
        raise ValueError("MH-TSB requires positive target/source learning rates")
    if not 0 <= horizon_safety_budget < 1 or eps <= 0:
        raise ValueError("invalid MH-TSB safety budget or epsilon")
    for horizon in horizon_tuple:
        if len(horizon_memory[horizon]) != len(parameters):
            raise ValueError(f"h={horizon} memory count does not match parameters")

    projected: list[torch.Tensor | None] = []
    source_sq = projected_sq = correction_sq = 0.0
    compared = aggregate_conflicts = zero_target_blocks = 0
    max_violation = 0.0
    active_total = 0
    horizon_stats = {
        horizon: {
            "valid_blocks": 0.0,
            "conflicting_blocks": 0.0,
            "active_blocks": 0.0,
            "source_dot_before": 0.0,
            "source_dot_after": 0.0,
            "lower_bound": 0.0,
            "max_violation": 0.0,
        }
        for horizon in horizon_tuple
    }

    for block_index, (parameter, target, source) in enumerate(
        zip(parameters, target_gradients, source_gradients)
    ):
        if target is None and source is None:
            projected.append(None)
            continue
        target_value = torch.zeros_like(parameter) if target is None else target.detach()
        source_value = torch.zeros_like(parameter) if source is None else source.detach()
        if target_value.shape != parameter.shape or source_value.shape != parameter.shape:
            raise ValueError(f"gradient shape mismatch at block {block_index}")
        if not torch.isfinite(target_value).all() or not torch.isfinite(source_value).all():
            raise RuntimeError(f"non-finite gradient at MH-TSB block {block_index}")
        compared += 1
        source_sq += float(source_value.double().square().sum())
        target_flat = target_value.reshape(-1).double()
        source_flat = source_value.reshape(-1).double()
        target_norm = float(target_flat.norm())
        aggregate_dot = float(torch.dot(target_flat, source_flat))
        aggregate_conflicts += int(aggregate_dot < 0)
        if target_norm * target_norm <= eps:
            value = torch.zeros_like(source_value)
            projected.append(value)
            correction_sq += float(source_value.double().square().sum())
            zero_target_blocks += 1
            continue

        normals: list[torch.Tensor] = [target_value / target_norm]
        lower_bounds: list[float] = [0.0]
        labels: list[int | None] = [None]
        for horizon in horizon_tuple:
            memory_value = horizon_memory[horizon][block_index].detach()
            if memory_value.shape != parameter.shape or not torch.isfinite(memory_value).all():
                raise RuntimeError(
                    f"invalid h={horizon} memory at MH-TSB block {block_index}"
                )
            memory_norm = float(memory_value.reshape(-1).double().norm())
            if memory_norm * memory_norm <= eps:
                continue
            normal = memory_value / memory_norm
            target_margin = float(
                torch.dot(normal.reshape(-1).double(), target_flat)
            )
            delta = (
                horizon_safety_budget
                * gamma_target
                / gamma_source
                * max(target_margin, 0.0)
            )
            normals.append(normal)
            lower_bounds.append(-delta)
            labels.append(horizon)

        value, details = _project_halfspace_intersection(
            source_value,
            normals,
            lower_bounds,
            feasibility_tolerance=feasibility_tolerance,
        )
        projected.append(value.detach())
        projected_sq += float(value.double().square().sum())
        correction_sq += float((value - source_value).double().square().sum())
        max_violation = max(max_violation, float(details["max_violation"]))
        active_total += int(details["active"].sum())
        for constraint_index, label in enumerate(labels):
            if label is None:
                continue
            stats = horizon_stats[label]
            before = float(details["before"][constraint_index])
            after = float(details["after"][constraint_index])
            lower = float(details["lower"][constraint_index])
            violation = max(0.0, lower - after)
            stats["valid_blocks"] += 1.0
            stats["conflicting_blocks"] += float(before < lower)
            stats["active_blocks"] += float(details["active"][constraint_index])
            stats["source_dot_before"] += before
            stats["source_dot_after"] += after
            stats["lower_bound"] += lower
            stats["max_violation"] = max(stats["max_violation"], violation)

    # zero-target blocks already contain zero, so their projected norm contribution is zero.
    source_norm = math.sqrt(source_sq)
    projected_norm = math.sqrt(projected_sq)
    correction_norm = math.sqrt(correction_sq)
    for stats in horizon_stats.values():
        valid = max(1.0, stats["valid_blocks"])
        stats["conflict_ratio"] = stats["conflicting_blocks"] / valid
        stats["active_ratio"] = stats["active_blocks"] / valid
    diagnostics: dict[str, Any] = {
        "scope": "parameter_tensor",
        "solver": "exact_active_set",
        "protected_horizons": list(horizon_tuple),
        "horizon_safety_budget": float(horizon_safety_budget),
        "compared_tensors": float(compared),
        "aggregate_conflicting_tensors": float(aggregate_conflicts),
        "aggregate_conflict_ratio": float(aggregate_conflicts / max(1, compared)),
        "zero_aggregate_target_tensors": float(zero_target_blocks),
        "active_constraints": float(active_total),
        "source_gradient_norm": source_norm,
        "projected_source_gradient_norm": projected_norm,
        "projection_correction_norm": correction_norm,
        "source_gradient_retention_ratio": projected_norm / max(source_norm, eps),
        "projection_correction_ratio": correction_norm / max(source_norm, eps),
        "max_constraint_violation": max_violation,
        "solver_failures": 0.0,
        "horizons": {str(horizon): horizon_stats[horizon] for horizon in horizon_tuple},
    }
    return tuple(projected), diagnostics


__all__ = [
    "export_horizon_gradient_memory",
    "initialize_horizon_gradient_memory",
    "project_source_gradients",
    "restore_horizon_gradient_memory",
    "update_horizon_gradient_memory",
    "validate_horizon_gradient_memory",
]
