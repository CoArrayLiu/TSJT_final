"""Stage 2/3 共用的 Spatial route 正则与独立 Expert Value diversity 更新。"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch


def spatial_route_regularization(
    router: torch.nn.Module,
    alpha: torch.Tensor,
    adjacency: torch.Tensor,
    regularization: Mapping[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 Stage 2/3 完全共享的加权 Spatial Router 正则。"""
    losses = router.domain_regularization(alpha, adjacency)
    expected = {
        "spatial_balance_loss",
        "spatial_entropy_loss",
        "spatial_graph_loss",
    }
    if set(losses) != expected:
        raise RuntimeError("Spatial Router regularization terms drifted")
    total = (
        float(regularization["spatial_balance"]) * losses["spatial_balance_loss"]
        + float(regularization["spatial_entropy"]) * losses["spatial_entropy_loss"]
        + float(regularization["spatial_graph"]) * losses["spatial_graph_loss"]
    )
    if not torch.isfinite(total):
        raise RuntimeError("non-finite weighted Spatial Router regularization")
    return total, losses


def apply_spatial_value_diversity_update(
    model: torch.nn.Module,
    *,
    weight: float,
    gamma: float,
    margin: float,
) -> dict[str, float]:
    """在 task update 后重新求值，并且只更新 Spatial Expert Values。"""
    if (
        not math.isfinite(weight)
        or not math.isfinite(gamma)
        or not math.isfinite(margin)
        or weight < 0.0
        or gamma < 0.0
        or margin < 0.0
    ):
        raise ValueError("invalid Spatial Value diversity update configuration")
    router: Any = model.spatial_router
    values = tuple(router.expert_values)
    if not values:
        raise RuntimeError("Spatial router has no Expert Values")
    # 不能复用 task forward 中的图：此处必须针对 task update 后的 Value 重新求梯度。
    loss = router.value_diversity_loss(margin=margin)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite Spatial Value diversity loss")
    gradients = torch.autograd.grad(loss, values, allow_unused=False)
    finite = torch.stack([torch.isfinite(value).all() for value in gradients]).all()
    if not bool(finite):
        raise RuntimeError("non-finite Spatial Value diversity gradient")
    raw_norm = math.sqrt(
        sum(float(gradient.detach().double().square().sum()) for gradient in gradients)
    )
    update_norm = math.sqrt(
        sum(
            float((gamma * weight * gradient).detach().double().square().sum())
            for gradient in gradients
        )
    )
    with torch.no_grad():
        for value, gradient in zip(values, gradients):
            value.add_(gradient, alpha=-(gamma * weight))
            if not torch.isfinite(value).all():
                raise RuntimeError("non-finite Spatial Value after diversity update")
    return {
        "spatial_value_diversity_loss": float(loss.detach()),
        "diversity_gradient_norm": raw_norm,
        "diversity_update_norm": update_norm,
    }


__all__ = [
    "apply_spatial_value_diversity_update",
    "spatial_route_regularization",
]
