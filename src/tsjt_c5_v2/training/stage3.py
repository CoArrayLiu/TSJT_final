"""Stage 3 paired-city fixed TSB 与独立 Spatial Value diversity 更新。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from tsjt_c5_v2.training import engine
from tsjt_c5_v2.training.multi_horizon_tsb import (
    initialize_horizon_gradient_memory,
    project_source_gradients,
    update_horizon_gradient_memory,
)
from tsjt_c5_v2.training.router_gradient import (
    initialize_target_gradient_memory,
    prompt_node_weights,
    target_safe_source_scale,
    update_target_gradient_memory,
    weighted_node_l1,
)
from tsjt_c5_v2.training.spatial_value import (
    apply_spatial_value_diversity_update,
    spatial_route_regularization,
)
from tsjt_c5_v2.training.tsb import (
    apply_projected_gradients,
)


def _assert_finite_tensors(
    label: str, values: Sequence[torch.Tensor | None]
) -> None:
    present = [(index, value) for index, value in enumerate(values) if value is not None]
    if not present:
        return
    checks = torch.stack([torch.isfinite(value).all() for _, value in present])
    if not bool(checks.all()):
        bad = next(index for (index, _), finite in zip(present, checks) if not bool(finite))
        raise RuntimeError(f"non-finite {label} tensor at index {bad}")


def _assert_finite_tree(label: str, value: Any) -> None:
    if isinstance(value, Mapping):
        for name, item in value.items():
            _assert_finite_tree(f"{label}.{name}", item)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite_tree(f"{label}[{index}]", item)
    elif isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise RuntimeError(f"non-finite diagnostic at {label}")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"non-finite diagnostic at {label}")


def _validate_stage3_initial_state(
    model: torch.nn.Module,
    named_parameters: Sequence[tuple[str, torch.nn.Parameter]],
) -> None:
    state = getattr(model, "_stage3_initial_state", None)
    expected_names = tuple(name for name, _ in named_parameters)
    if not isinstance(state, Mapping) or set(state) != set(expected_names):
        raise RuntimeError("Stage 3 initial-state parameter names mismatch")
    for name, parameter in named_parameters:
        initial = state[name]
        if not isinstance(initial, torch.Tensor):
            raise RuntimeError(f"Stage 3 initial state {name} is not a tensor")
        if initial.shape != parameter.shape or initial.dtype != parameter.dtype:
            raise RuntimeError(f"Stage 3 initial state {name} shape/dtype mismatch")
        if not torch.isfinite(initial).all():
            raise RuntimeError(f"Stage 3 initial state {name} is non-finite")


def forecast_route_objective(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    adjacency: torch.Tensor,
    regularization: Mapping[str, Any],
    node_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """域目标只包含 forecast 与三项域相关空间正则，不含 Value diversity。"""
    result = model(x, adjacency, horizon=y.shape[1], return_aux=True)
    if not isinstance(result, dict):
        raise RuntimeError("C5 objective requires model auxiliary outputs")
    prediction = result["prediction"]
    if prediction.shape != y.shape:
        raise RuntimeError(f"prediction shape {prediction.shape} != target {y.shape}")
    forecast, unweighted_forecast = weighted_node_l1(prediction, y, node_weights)
    route_regularizer, route_losses = spatial_route_regularization(
        model.spatial_router,
        result["spatial_alpha"],
        adjacency,
        regularization,
    )
    losses = {
        "forecast": forecast,
        "unweighted_forecast": unweighted_forecast,
        **route_losses,
    }
    total = losses["forecast"] + route_regularizer
    losses["domain_objective"] = total
    if not torch.isfinite(total) or not torch.isfinite(prediction).all():
        raise RuntimeError("non-finite Stage 3 domain objective or prediction")
    return total, losses, result


def _target_horizon_objectives(
    target_losses: Mapping[str, torch.Tensor],
    target_aux: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    horizons: Sequence[int],
) -> dict[int, torch.Tensor]:
    """从同一次 target forward 构造 forecast_h + 完整 route regularizer。"""
    prediction = target_aux["prediction"]
    if prediction.shape != y.shape:
        raise RuntimeError("target horizon objective prediction/label shape mismatch")
    horizon_tuple = tuple(int(horizon) for horizon in horizons)
    if (
        not horizon_tuple
        or len(set(horizon_tuple)) != len(horizon_tuple)
        or any(horizon < 1 or horizon > y.shape[1] for horizon in horizon_tuple)
    ):
        raise ValueError("protected horizons are invalid for target prediction")
    route_regularizer = (
        target_losses["domain_objective"] - target_losses["forecast"]
    )
    point_losses = (prediction - y).abs().mean(dim=(0, 2, 3))
    objectives = {
        horizon: point_losses[horizon - 1] + route_regularizer
        for horizon in horizon_tuple
    }
    if not all(torch.isfinite(value) for value in objectives.values()):
        raise RuntimeError("non-finite target horizon objective")
    return objectives


def _add_gradients(
    accumulator: list[torch.Tensor | None],
    gradients: Sequence[torch.Tensor | None],
) -> None:
    for index, gradient in enumerate(gradients):
        if gradient is None:
            continue
        value = gradient.detach()
        if not torch.isfinite(value).all():
            raise RuntimeError(f"non-finite source gradient tensor at index {index}")
        accumulator[index] = (
            value.clone() if accumulator[index] is None else accumulator[index] + value
        )
        if not torch.isfinite(accumulator[index]).all():
            raise RuntimeError(f"non-finite accumulated source gradient at index {index}")


def _source_gradients(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    logical_count: int,
    regularization: Mapping[str, Any],
    node_routing: Mapping[str, Any],
    target_alpha: torch.Tensor,
    device: torch.device,
) -> tuple[
    tuple[torch.Tensor | None, ...],
    dict[str, float],
    dict[str, torch.Tensor],
    dict[str, float],
]:
    accumulated: list[torch.Tensor | None] = [None] * len(parameters)
    loss_sums: dict[str, float] = {}
    observed = 0
    last_aux: dict[str, torch.Tensor] | None = None
    routing_sums: dict[str, float] = {}
    for x, y, adjacency in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        # 一次无权重 forward 先取得当前源节点 Router 分配；随后只重组同一计算图
        # 中的节点 forecast loss，不重复模型 forward。
        objective, losses, aux = forecast_route_objective(
            model, x, y, adjacency, regularization
        )
        weights, routing = prompt_node_weights(
            aux["spatial_alpha"],
            target_alpha,
            tuple(model.spatial_router.expert_values),
            node_routing,
        )
        prediction = aux["prediction"]
        weighted_forecast, _ = weighted_node_l1(prediction, y, weights)
        unweighted_forecast = losses["forecast"]
        objective = objective - unweighted_forecast + weighted_forecast
        losses["unweighted_forecast"] = unweighted_forecast
        losses["forecast"] = weighted_forecast
        losses["domain_objective"] = objective
        count = int(x.shape[0])
        gradients = torch.autograd.grad(
            objective * (count / logical_count),
            parameters,
            allow_unused=True,
            retain_graph=False,
        )
        _assert_finite_tensors("source gradient", gradients)
        _add_gradients(accumulated, gradients)
        for name, value in losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + float(value.detach()) * count
        for name, value in routing.items():
            routing_sums[name] = routing_sums.get(name, 0.0) + float(value) * count
        observed += count
        last_aux = aux
    if observed != logical_count or last_aux is None:
        raise RuntimeError(f"source logical batch expected {logical_count}, got {observed}")
    return (
        tuple(accumulated),
        {name: value / observed for name, value in loss_sums.items()},
        last_aux,
        {name: value / observed for name, value in routing_sums.items()},
    )


def _projected_gradient_diagnostics(
    target: Sequence[torch.Tensor | None],
    source: Sequence[torch.Tensor | None],
    projected: Sequence[torch.Tensor | None],
    parameters: Sequence[torch.nn.Parameter],
    gamma_target: float,
    gamma_source: float,
    source_scale: float,
) -> dict[str, float]:
    """按实际 MH 投影梯度计算全局范数，避免再次调用单方向 TSB。"""
    if not (
        len(target) == len(source) == len(projected) == len(parameters)
    ):
        raise ValueError("MH diagnostic gradient tuple lengths differ")
    target_sq = source_sq = projected_sq = update_sq = 0.0
    conflicts = compared = 0
    for parameter, target_gradient, source_gradient, projected_gradient in zip(
        parameters, target, source, projected
    ):
        if (
            target_gradient is None
            and source_gradient is None
            and projected_gradient is None
        ):
            continue
        tg = torch.zeros_like(parameter) if target_gradient is None else target_gradient
        sg = torch.zeros_like(parameter) if source_gradient is None else source_gradient
        pg = (
            torch.zeros_like(parameter)
            if projected_gradient is None
            else projected_gradient
        )
        compared += 1
        conflicts += int(
            float(torch.dot(tg.detach().reshape(-1).double(), sg.detach().reshape(-1).double()))
            < 0
        )
        target_sq += float(tg.detach().double().square().sum())
        source_sq += float(sg.detach().double().square().sum())
        projected_sq += float(pg.detach().double().square().sum())
        update = gamma_target * tg + gamma_source * source_scale * pg
        update_sq += float(update.detach().double().square().sum())
    return {
        "target_grad_norm": math.sqrt(target_sq),
        "source_grad_norm": math.sqrt(source_sq),
        "filtered_source_grad_norm": math.sqrt(projected_sq),
        "scaled_filtered_source_grad_norm": source_scale * math.sqrt(projected_sq),
        "update_norm": math.sqrt(update_sq),
        "compared_tensors": float(compared),
        "conflicting_tensors": float(conflicts),
        "conflict_ratio": float(conflicts / max(1, compared)),
    }


def _horizon_memory_cosine(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    horizons: Sequence[int],
    eps: float,
) -> list[list[float]]:
    """一次遍历参数块构造 horizon-memory 全局 cosine matrix。"""
    horizon_tuple = tuple(int(horizon) for horizon in horizons)
    if eps <= 0 or not horizon_tuple:
        raise ValueError("invalid horizon-memory cosine configuration")
    device = parameters[0].device
    gram = torch.zeros(
        (len(horizon_tuple), len(horizon_tuple)),
        device=device,
        dtype=torch.float64,
    )
    for block_index in range(len(parameters)):
        values = torch.stack(
            [
                model._horizon_gradient_memory[horizon][block_index]
                .detach()
                .reshape(-1)
                .double()
                for horizon in horizon_tuple
            ],
            dim=0,
        )
        gram.add_(values @ values.T)
    norms = gram.diagonal().clamp_min(0.0).sqrt()
    denominator = norms[:, None] * norms[None, :]
    cosine = torch.where(
        denominator > eps,
        gram / denominator.clamp_min(eps),
        torch.zeros_like(gram),
    )
    return cosine.cpu().tolist()


def _block_diagnostics(
    names: Sequence[str],
    parameters: Sequence[torch.nn.Parameter],
    target: Sequence[torch.Tensor | None],
    source: Sequence[torch.Tensor | None],
    projected: Sequence[torch.Tensor | None],
    gamma_target: float,
    gamma_source: float,
    source_scale: float = 1.0,
) -> dict[str, dict[str, float | bool]]:
    diagnostics: dict[str, dict[str, float | bool]] = {}
    for name, parameter, target_gradient, source_gradient, projected_gradient in zip(
        names, parameters, target, source, projected
    ):
        if (
            target_gradient is None
            and source_gradient is None
            and projected_gradient is None
        ):
            continue
        tg = torch.zeros_like(parameter) if target_gradient is None else target_gradient
        sg = torch.zeros_like(parameter) if source_gradient is None else source_gradient
        pg = (
            torch.zeros_like(parameter)
            if projected_gradient is None
            else projected_gradient
        )
        update = gamma_target * tg + gamma_source * source_scale * pg
        before_dot = float(
            torch.dot(tg.detach().reshape(-1).double(), sg.detach().reshape(-1).double())
        )
        after_dot = float(
            torch.dot(tg.detach().reshape(-1).double(), pg.detach().reshape(-1).double())
        )
        diagnostics[name] = {
            "target_gradient_norm": float(tg.detach().double().norm()),
            "source_gradient_norm": float(sg.detach().double().norm()),
            "projected_source_gradient_norm": float(pg.detach().double().norm()),
            "target_source_dot": before_dot,
            "target_projected_source_dot": after_dot,
            "conflict": before_dot < 0,
            "task_update_norm": float(update.detach().double().norm()),
        }
    return diagnostics


def _entropy(probabilities: torch.Tensor, normalizer: float | None = None) -> torch.Tensor:
    entropy = -(
        probabilities * probabilities.clamp_min(1e-12).log()
    ).sum(dim=-1)
    return entropy if normalizer is None else entropy / normalizer


def _route_diagnostics(
    model: torch.nn.Module,
    target: Mapping[str, torch.Tensor],
    source: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    temporal_alpha = target["temporal_alpha"].detach()
    temporal_beta = target["temporal_beta"].detach()
    spatial_alpha = target["spatial_alpha"].detach()
    cross = target["temporal_cross_attention"].detach()
    top = spatial_alpha.argmax(dim=-1).flatten()
    expert_count = int(model.spatial_router.expert_count)
    top_counts = torch.bincount(top, minlength=expert_count)
    spatial_entropy = _entropy(spatial_alpha)
    effective = spatial_entropy.exp().mean()

    def rms(name: str) -> float:
        return float(target[name].detach().float().square().mean().sqrt())

    def js(left: torch.Tensor, right: torch.Tensor) -> float:
        left = left.flatten().float()
        right = right.flatten().float()
        left = left / left.sum().clamp_min(1e-12)
        right = right / right.sum().clamp_min(1e-12)
        middle = (left + right) / 2
        value = 0.5 * (
            (left * (left.clamp_min(1e-12).log() - middle.clamp_min(1e-12).log())).sum()
            + (right * (right.clamp_min(1e-12).log() - middle.clamp_min(1e-12).log())).sum()
        )
        return float(value)

    target_temporal_load_by_horizon = temporal_alpha.mean(dim=(0, 1))
    source_temporal_load_by_horizon = source["temporal_alpha"].detach().mean(
        dim=(0, 1)
    )
    target_temporal_load = target_temporal_load_by_horizon.mean(dim=0)
    source_temporal_load = source_temporal_load_by_horizon.mean(dim=0)
    alpha_entropy_by_horizon = _entropy(temporal_alpha).mean(dim=(0, 1))
    alpha_max_by_horizon = temporal_alpha.max(dim=-1).values.mean(dim=(0, 1))
    candidates = target["temporal_scale_candidates"].detach()[..., 0]
    actual_mixture = (temporal_alpha * candidates).sum(dim=-1)
    uniform_mixture = candidates.mean(dim=-1)
    shuffled_mixture = (
        temporal_alpha.roll(shifts=1, dims=2) * candidates
    ).sum(dim=-1)
    target_beta_load = temporal_beta.mean(dim=(0, 1))
    source_beta_load = source["temporal_beta"].detach().mean(dim=(0, 1))
    values = torch.stack(tuple(model.spatial_router.expert_values)).detach().flatten(1)
    value_cosine = F.normalize(values, dim=-1) @ F.normalize(values, dim=-1).T
    off_diagonal = value_cosine[
        ~torch.eye(expert_count, device=value_cosine.device, dtype=torch.bool)
    ]
    knowledge = target["knowledge_graph"].detach()
    diagonal = knowledge.diagonal(dim1=-2, dim2=-1)
    off_mask = (~torch.eye(
        knowledge.shape[-1], device=knowledge.device, dtype=torch.bool
    )).unsqueeze(0).expand_as(knowledge)
    return {
        "scope": "last_logical_update",
        "temporal": {
            "scale_load": target_temporal_load.cpu().tolist(),
            "scale_load_by_horizon": target_temporal_load_by_horizon.cpu().tolist(),
            "alpha_entropy": float(alpha_entropy_by_horizon.mean()),
            "alpha_entropy_by_horizon": alpha_entropy_by_horizon.cpu().tolist(),
            "alpha_max_probability": float(alpha_max_by_horizon.mean()),
            "alpha_max_probability_by_horizon": alpha_max_by_horizon.cpu().tolist(),
            "horizon_time_attention": target["temporal_horizon_time_attention"]
            .detach()
            .mean(dim=(0, 1))
            .cpu()
            .tolist(),
            "router_temperature": float(
                target["temporal_router_temperature"].detach()
            ),
            "uniform_alpha_prediction_delta_rms": float(
                (actual_mixture - uniform_mixture).float().square().mean().sqrt()
            ),
            "horizon_shuffled_alpha_prediction_delta_rms": float(
                (actual_mixture - shuffled_mixture).float().square().mean().sqrt()
            ),
            "prototype_load": target_beta_load.cpu().tolist(),
            "beta_entropy_by_scale": _entropy(temporal_beta).mean(dim=(0, 1)).cpu().tolist(),
            "beta_max_probability_by_scale": (
                temporal_beta.max(dim=-1).values.mean(dim=(0, 1)).cpu().tolist()
            ),
            "cross_attention_entropy": float(_entropy(cross).mean()),
            "prompt_rms": rms("temporal_prompt"),
            "fusion_role": "horizon_conditioned_unavoidable_mixture",
            "source_target_scale_js": js(target_temporal_load, source_temporal_load),
            "source_target_scale_js_by_horizon": [
                js(target_temporal_load_by_horizon[horizon], source_temporal_load_by_horizon[horizon])
                for horizon in range(temporal_alpha.shape[2])
            ],
            "source_target_prototype_js": js(target_beta_load, source_beta_load),
        },
        "spatial": {
            "soft_load": spatial_alpha.mean(dim=(0, 1)).cpu().tolist(),
            "top1_count": top_counts.cpu().tolist(),
            "top1_ratio": (top_counts / max(top.numel(), 1)).cpu().tolist(),
            "route_entropy": float(spatial_entropy.mean()),
            "mean_max_probability": float(spatial_alpha.max(dim=-1).values.mean()),
            "effective_expert_count": float(effective),
            "query_rms": rms("spatial_query"),
            "logit_rms": rms("spatial_logits"),
            "retrieved_value_rms": rms("spatial_retrieved"),
            "prompt_rms": rms("spatial_prompt"),
            "fusion_role": "normalized_bounded_gate",
            "value_pairwise_cosine_mean": float(off_diagonal.mean()),
            "value_pairwise_cosine_max_abs": float(off_diagonal.abs().max()),
        },
        "joint": {
            "joint_prompt_rms": rms("joint_prompt"),
            "spatial_base_prompt_rms": rms("spatial_prompt"),
            "fusion_input_order": ["normalized_spatial_prompt", "normalized_temporal_prompt"],
            "spatial_prompt_gate": float(target["spatial_prompt_gate"].detach()),
            "temporal_prompt_gate": float(target["temporal_prompt_gate"].detach()),
            "fusion_delta_rms": rms("prompt_fusion_delta"),
            "knowledge_graph_diagonal_mean": float(diagonal.mean()),
            "knowledge_graph_off_diagonal_mean": float(knowledge[off_mask].mean()),
            "knowledge_graph_finite": bool(torch.isfinite(knowledge).all()),
            "knowledge_graph_source": "normalized_spatial_prompt",
            "decoder_residual_rms": rms("decoder_residual"),
            "cprr_delta_rms": float(target["cprr_delta_rms"].detach()),
            "cprr_delta_to_decoder_rms_ratio": float(
                target["cprr_delta_to_decoder_rms_ratio"].detach()
            ),
        },
    }


def train_epoch(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    epoch: int,
    config: Mapping[str, Any],
    target_dataset: Any,
    target_adjacency: torch.Tensor,
    source_datasets: Mapping[str, Any],
    source_adjacencies: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    """执行 forecast/route task TSB，再独立更新一次 Spatial Values。"""
    started = time.perf_counter()
    run = config["run"]
    train = config["train"]
    regularization = config["regularization"]
    stable_named_parameters = tuple(model.stage3_named_parameters())
    if len(stable_named_parameters) != len(parameters) or any(
        expected is not actual
        for (_, expected), actual in zip(stable_named_parameters, parameters)
    ):
        raise RuntimeError("Stage 3 parameter ordering is not the model stable ordering")
    node_routing = train["node_gradient_routing"]
    multi_horizon = train["multi_horizon_tsb"]
    horizons = tuple(int(value) for value in multi_horizon["protected_horizons"])
    names = [name for name, _ in stable_named_parameters]
    if not hasattr(model, "_stage3_initial_state"):
        model._stage3_initial_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in stable_named_parameters
        }
    _validate_stage3_initial_state(model, stable_named_parameters)
    initialize_target_gradient_memory(model, parameters)
    initialize_horizon_gradient_memory(model, parameters, horizons)
    target_loader = engine._epoch_loader(
        target_dataset,
        batch_size=int(train["target_batch_size"]),
        seed=int(run["seed"]) + epoch * 10007,
        shuffle=True,
        num_workers=int(run.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    source_cities = tuple(source_datasets)
    allocations = engine._source_allocation(source_cities, int(train["source_batch_size"]))
    cursors: dict[str, engine._CyclingCursor] = {}
    for index, city in enumerate(source_cities):
        loader = engine._epoch_loader(
            source_datasets[city],
            batch_size=int(train["source_microbatch_size"]),
            seed=int(run["seed"]) + epoch * 10007 + (index + 1) * 1000003,
            shuffle=True,
            num_workers=int(run.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        cursors[city] = engine._CyclingCursor(loader)

    gamma_target = float(train["gamma_target"])
    gamma_source = float(train["gamma_source"])
    gamma_div = float(train["gamma_diversity"])
    if gamma_div != gamma_target:
        raise RuntimeError("gamma_diversity must equal gamma_target")
    target_sums: dict[str, float] = {}
    source_sums: dict[str, float] = {}
    diversity_sums: dict[str, float] = {}
    global_diagnostic_sums: dict[str, float] = {}
    node_routing_sums: dict[str, float] = {}
    target_safety_sums: dict[str, float] = {}
    block_sums: dict[str, dict[str, float]] = {}
    mh_scalar_sums: dict[str, float] = {}
    mh_horizon_sums: dict[int, dict[str, float]] = {
        horizon: {} for horizon in horizons
    }
    horizon_memory_norm_sums: dict[int, float] = {
        horizon: 0.0 for horizon in horizons
    }
    target_samples = source_samples = updates = 0
    last_target_aux: dict[str, torch.Tensor] | None = None
    last_source_aux: dict[str, torch.Tensor] | None = None
    total_update_norm_sum = 0.0
    model.train()
    model.assert_temporal_value_unchanged()
    for x, y in target_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        before = [parameter.detach().clone() for parameter in parameters]
        target_objective, target_losses, target_aux = forecast_route_objective(
            model, x, y, target_adjacency, regularization
        )
        horizon_objectives = _target_horizon_objectives(
            target_losses, target_aux, y, horizons
        )
        target_gradients = torch.autograd.grad(
            target_objective, parameters, allow_unused=True, retain_graph=True
        )
        _assert_finite_tensors("target gradient", target_gradients)
        horizon_gradients: dict[int, tuple[torch.Tensor | None, ...]] = {}
        for horizon_index, (horizon, objective) in enumerate(
            horizon_objectives.items()
        ):
            gradients = torch.autograd.grad(
                objective,
                parameters,
                allow_unused=True,
                retain_graph=horizon_index < len(horizons) - 1,
            )
            _assert_finite_tensors(f"target horizon {horizon} gradient", gradients)
            horizon_gradients[horizon] = gradients
            target_losses[f"horizon_{horizon}_objective"] = objective
        memory_diagnostics = update_target_gradient_memory(
            model,
            parameters,
            target_gradients,
            float(node_routing["target_gradient_memory_decay"]),
        )
        horizon_memory_diagnostics = update_horizon_gradient_memory(
            model,
            parameters,
            horizon_gradients,
            horizons=horizons,
            decay=float(multi_horizon["memory_decay"]),
        )
        source_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for city in source_cities:
            chunks = cursors[city].take(allocations[city])
            source_batches.append(
                (
                    torch.cat([chunk[0] for chunk in chunks]),
                    torch.cat([chunk[1] for chunk in chunks]),
                    source_adjacencies[city],
                )
            )
        source_gradients, source_losses, source_aux, routing_diagnostics = _source_gradients(
            model,
            parameters,
            source_batches,
            int(train["source_batch_size"]),
            regularization,
            node_routing,
            target_aux["spatial_alpha"].detach(),
            device,
        )
        _assert_finite_tensors("source logical gradient", source_gradients)
        projected_source_gradients, mh_diagnostics = project_source_gradients(
            parameters,
            target_gradients,
            source_gradients,
            model._horizon_gradient_memory,
            horizons=horizons,
            gamma_target=gamma_target,
            gamma_source=gamma_source,
            horizon_safety_budget=float(
                multi_horizon["horizon_safety_budget"]
            ),
            eps=float(multi_horizon["eps"]),
            feasibility_tolerance=float(
                multi_horizon["feasibility_tolerance"]
            ),
        )
        _assert_finite_tensors(
            "multi-horizon projected source gradient", projected_source_gradients
        )
        safety_diagnostics = target_safe_source_scale(
            model._target_gradient_memory,
            target_gradients,
            projected_source_gradients,
            gamma_target=gamma_target,
            gamma_source=gamma_source,
            safety_budget=float(node_routing["target_safe_safety_budget"]),
            eps=float(node_routing["eps"]),
        )
        source_scale = float(safety_diagnostics["target_safe_source_scale"])
        global_diagnostics = _projected_gradient_diagnostics(
            target_gradients,
            source_gradients,
            projected_source_gradients,
            parameters,
            gamma_target,
            gamma_source,
            source_scale,
        )
        blocks = _block_diagnostics(
            names,
            parameters,
            target_gradients,
            source_gradients,
            projected_source_gradients,
            gamma_target,
            gamma_source,
            source_scale,
        )
        _assert_finite_tree("multi_horizon_tsb_diagnostics", mh_diagnostics)
        _assert_finite_tree("global_gradient_diagnostics", global_diagnostics)
        _assert_finite_tree("parameter_block_diagnostics", blocks)
        applied = apply_projected_gradients(
            parameters,
            target_gradients,
            projected_source_gradients,
            gamma_target,
            gamma_source,
            source_scale=source_scale,
        )
        if applied["compared_tensors"] != global_diagnostics["compared_tensors"]:
            raise RuntimeError("MH-TSB diagnostics disagree with the applied task update")
        if (
            abs(
                mh_diagnostics["aggregate_conflict_ratio"]
                - global_diagnostics["conflict_ratio"]
            )
            > 1e-12
        ):
            raise RuntimeError("MH-TSB aggregate conflict diagnostics drifted")
        diversity = apply_spatial_value_diversity_update(
            model,
            weight=float(regularization["spatial_value_diversity"]),
            gamma=gamma_div,
            margin=float(regularization["spatial_value_margin"]),
        )
        total_update_norm = math.sqrt(
            sum(
                float((parameter.detach() - old).double().square().sum())
                for parameter, old in zip(parameters, before)
            )
        )
        if not math.isfinite(total_update_norm):
            raise RuntimeError("non-finite Stage 3 total update norm")
        _assert_finite_tensors("Stage 3 parameter", parameters)
        model.assert_temporal_value_unchanged()
        for name, value in target_losses.items():
            target_sums[name] = target_sums.get(name, 0.0) + float(value.detach()) * x.shape[0]
        for name, value in source_losses.items():
            source_sums[name] = (
                source_sums.get(name, 0.0)
                + value * int(train["source_batch_size"])
            )
        for name, value in diversity.items():
            diversity_sums[name] = diversity_sums.get(name, 0.0) + value
        for name, value in global_diagnostics.items():
            global_diagnostic_sums[name] = global_diagnostic_sums.get(name, 0.0) + float(value)
        for name, value in routing_diagnostics.items():
            node_routing_sums[name] = node_routing_sums.get(name, 0.0) + float(value)
        for name, value in {**memory_diagnostics, **safety_diagnostics}.items():
            target_safety_sums[name] = target_safety_sums.get(name, 0.0) + float(value)
        for name, value in mh_diagnostics.items():
            if isinstance(value, (int, float)):
                mh_scalar_sums[name] = mh_scalar_sums.get(name, 0.0) + float(value)
        for horizon in horizons:
            horizon_values = mh_diagnostics["horizons"][str(horizon)]
            aggregate = mh_horizon_sums[horizon]
            for metric, value in horizon_values.items():
                aggregate[metric] = aggregate.get(metric, 0.0) + float(value)
            horizon_memory_norm_sums[horizon] += float(
                horizon_memory_diagnostics["horizon_gradient_memory_norms"][
                    str(horizon)
                ]
            )
        for parameter_name, values in blocks.items():
            aggregate = block_sums.setdefault(parameter_name, {})
            for metric, value in values.items():
                if isinstance(value, bool):
                    aggregate[metric] = aggregate.get(metric, 0.0) + float(value)
                else:
                    aggregate[metric] = aggregate.get(metric, 0.0) + float(value)
        total_update_norm_sum += total_update_norm
        target_samples += int(x.shape[0])
        source_samples += int(train["source_batch_size"])
        updates += 1
        last_target_aux = target_aux
        last_source_aux = source_aux
    if last_target_aux is None or last_source_aux is None:
        raise RuntimeError("Stage 3 target loader produced no logical updates")
    route = _route_diagnostics(model, last_target_aux, last_source_aux)
    initial_state = model._stage3_initial_state
    cumulative: dict[str, float] = {}
    for label, prefix in (
        ("temporal_retrieval", "temporal_bank."),
        ("spatial_router", "spatial_router."),
    ):
        squared = 0.0
        for name, parameter in model.stage3_named_parameters():
            if name.startswith(prefix):
                initial = initial_state[name].to(device=parameter.device, dtype=parameter.dtype)
                squared += float((parameter.detach() - initial).double().square().sum())
        cumulative[label] = math.sqrt(squared)
    route["cumulative_parameter_change_norm"] = cumulative
    _assert_finite_tree("route_diagnostics", route)
    if route["spatial"]["effective_expert_count"] <= 1.0:
        raise RuntimeError("Spatial Router collapsed to one effective expert")
    horizon_memory_cosine = _horizon_memory_cosine(
        model,
        parameters,
        horizons,
        float(multi_horizon["eps"]),
    )
    record = {
        "epoch": epoch,
        "target_losses": {name: value / target_samples for name, value in target_sums.items()},
        "source_losses": {name: value / source_samples for name, value in source_sums.items()},
        "regularization": {
            **{name: value / updates for name, value in diversity_sums.items()},
            "weights": dict(regularization),
            "separation": (
                "diversity excluded from target/source gradients and "
                "recomputed after task TSB"
            ),
        },
        "target_samples": target_samples,
        "source_samples": source_samples,
        "logical_updates": updates,
        "source_allocation": allocations,
        "source_cycles": {city: cursor.cycles for city, cursor in cursors.items()},
        "source_gradient_semantics": "sample-weighted logical mean; diversity excluded",
        "node_gradient_routing": {
            **{name: value / updates for name, value in node_routing_sums.items()},
            "configuration": dict(node_routing),
            "semantics": "Prompt-aware target-set Top-k; detached mean-normalized node weights",
        },
        "multi_horizon_tsb": {
            **{name: value / updates for name, value in mh_scalar_sums.items()},
            "configuration": dict(multi_horizon),
            "horizon_gradient_memory_step": float(
                model._horizon_gradient_memory_steps
            ),
            "horizon_memory_cosine": horizon_memory_cosine,
            "semantics": (
                "NPM-weighted aggregate source; aggregate hard constraint plus "
                "budgeted horizon-memory constraints; exact active-set projection"
            ),
            "horizons": {
                str(horizon): {
                    **{
                        metric: value / updates
                        for metric, value in mh_horizon_sums[horizon].items()
                    },
                    "memory_norm": horizon_memory_norm_sums[horizon] / updates,
                }
                for horizon in horizons
            },
        },
        "diagnostics": {
            **{name: value / updates for name, value in global_diagnostic_sums.items()},
            **{name: value / updates for name, value in target_safety_sums.items()},
            "target_gradient_memory_step": float(model._target_gradient_memory_steps),
            "total_update_norm": total_update_norm_sum / updates,
            "parameter_blocks": {
                parameter_name: {
                    metric: value / updates for metric, value in values.items()
                }
                for parameter_name, values in block_sums.items()
            },
            "routes": route,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    _assert_finite_tree("stage3_epoch_record", record)
    return record


__all__ = ["forecast_route_objective", "train_epoch"]
