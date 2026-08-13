"""Task-Specific Block（TSB）源梯度冲突过滤与显式参数更新。

C5 不使用常规 optimizer.step。每次 logical update 分别计算目标梯度 ``g_t``
和多源梯度 ``g_s``，将源梯度分成相对目标梯度的平行分量与正交分量。若平行分量
方向与目标相反，则只删除该冲突分量；正交分量始终保留。随后用两个独立步长直接
更新参数。
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


def filter_source_gradient(
    target_gradient: torch.Tensor,
    source_gradient: torch.Tensor,
    eps: float = 1e-12,
    *,
    check_finite: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """对单个参数张量应用 TSJT Equation (9–10)。

    设源梯度 ``g_s = parallel + orthogonal``。当 ``<g_s,g_t> >= 0`` 时返回完整
    ``g_s``；当内积为负时返回 ``orthogonal``。若目标梯度范数接近零，方向没有
    定义，为避免源域独自改变目标模型，本实现返回零源梯度。

    第二个返回值保留分解结果和内积，供训练日志统计冲突率。
    """

    if target_gradient.shape != source_gradient.shape:
        raise ValueError("target/source gradient shapes differ")
    if check_finite:
        finite = torch.stack((
            torch.isfinite(target_gradient).all(),
            torch.isfinite(source_gradient).all(),
        )).all()
        if not bool(finite):
            raise RuntimeError("non-finite target/source gradient entered TSB")
    # 一个参数张量整体作为一个 TSB block。标量几何用 float64 计算，避免有限的
    # float32 梯度在平方和/内积阶段提前溢出；最终更新仍保持参数原 dtype。
    target_flat = target_gradient.detach().reshape(-1).double()
    source_flat = source_gradient.detach().reshape(-1).double()
    target_norm_sq = torch.dot(target_flat, target_flat)
    if target_norm_sq <= eps:
        zero = torch.zeros_like(source_gradient)
        return zero, {
            "parallel": zero,
            "orthogonal": zero,
            "dot": torch.zeros((), device=source_gradient.device, dtype=torch.float64),
        }
    dot = torch.dot(source_flat, target_flat)
    coefficient = (dot / target_norm_sq).to(dtype=target_gradient.dtype)
    parallel = coefficient * target_gradient
    orthogonal = source_gradient - parallel
    filtered = orthogonal + (parallel if dot >= 0 else torch.zeros_like(parallel))
    if check_finite and not torch.isfinite(filtered).all():
        raise RuntimeError("non-finite filtered source gradient produced by TSB")
    return filtered, {"parallel": parallel, "orthogonal": orthogonal, "dot": dot}


def _gradients(
    loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
    retain_graph: bool,
) -> tuple[torch.Tensor | None, ...]:
    """通过 autograd 计算损失对全部共享参数的梯度。

    ``allow_unused=True`` 允许某个 horizon 暂时不经过个别参数；对应位置返回 None，
    后续更新会把它视作零梯度。
    """
    return torch.autograd.grad(
        loss,
        parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )


@torch.no_grad()
def _apply(
    parameters: list[torch.nn.Parameter],
    target_gradients: tuple[torch.Tensor | None, ...],
    source_gradients: tuple[torch.Tensor | None, ...],
    gamma_target: float,
    gamma_source: float,
    source_scale: float = 1.0,
) -> dict[str, float]:
    """在 ``no_grad`` 环境中原地执行目标更新和过滤后的源更新。

    更新公式为 ``theta -= gamma_target*g_t + gamma_source*source_scale*filtered(g_s)``。
    返回参与比较的参数张量数、冲突张量数和冲突比例。
    """
    gradients = [
        gradient
        for pair in zip(target_gradients, source_gradients)
        for gradient in pair
        if gradient is not None
    ]
    finite_inputs = [torch.isfinite(parameter).all() for parameter in parameters]
    finite_inputs.extend(torch.isfinite(gradient).all() for gradient in gradients)
    if finite_inputs and not bool(torch.stack(finite_inputs).all()):
        raise RuntimeError("non-finite parameter or gradient entered TSB update")
    if not 0.0 <= source_scale <= 1.0:
        raise ValueError("source_scale must be in [0,1]")
    conflict_count = 0
    compared_count = 0
    for parameter, target_gradient, source_gradient in zip(
        parameters, target_gradients, source_gradients
    ):
        if target_gradient is None and source_gradient is None:
            continue
        if target_gradient is None:
            target_gradient = torch.zeros_like(parameter)
        if source_gradient is None:
            source_gradient = torch.zeros_like(parameter)
        filtered, parts = filter_source_gradient(
            target_gradient, source_gradient, check_finite=False
        )
        compared_count += 1
        conflict_count += int(parts["dot"].item() < 0)
        # 不创建 optimizer state；两个来源的梯度使用各自固定步长直接相加。
        parameter.add_(target_gradient, alpha=-gamma_target)
        parameter.add_(filtered, alpha=-(gamma_source * source_scale))
    if parameters and not bool(
        torch.stack([torch.isfinite(parameter).all() for parameter in parameters]).all()
    ):
        raise RuntimeError("non-finite parameter produced by TSB update")
    return {
        "compared_tensors": float(compared_count),
        "conflicting_tensors": float(conflict_count),
        "conflict_ratio": float(conflict_count / max(1, compared_count)),
        "source_scale": float(source_scale),
    }


def filter_source_gradients(
    parameters: Iterable[torch.nn.Parameter],
    target_gradients: tuple[torch.Tensor | None, ...],
    source_gradients: tuple[torch.Tensor | None, ...],
) -> tuple[tuple[torch.Tensor | None, ...], dict[str, float]]:
    """按稳定参数张量边界执行 TSB，但暂不修改参数。"""
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if len(trainable) != len(target_gradients) or len(trainable) != len(source_gradients):
        raise ValueError("gradient tuple length does not match trainable parameter count")
    filtered: list[torch.Tensor | None] = []
    conflicts = compared = 0
    for parameter, target, source in zip(trainable, target_gradients, source_gradients):
        if target is None and source is None:
            filtered.append(None)
            continue
        target_value = torch.zeros_like(parameter) if target is None else target
        source_value = torch.zeros_like(parameter) if source is None else source
        value, parts = filter_source_gradient(target_value, source_value)
        filtered.append(value.detach())
        compared += 1
        conflicts += int(float(parts["dot"]) < 0)
    return tuple(filtered), {
        "compared_tensors": float(compared),
        "conflicting_tensors": float(conflicts),
        "conflict_ratio": float(conflicts / max(1, compared)),
    }


def apply_tsb_gradients(
    parameters: Iterable[torch.nn.Parameter],
    target_gradients: tuple[torch.Tensor | None, ...],
    source_gradients: tuple[torch.Tensor | None, ...],
    gamma_target: float,
    gamma_source: float,
    *,
    source_scale: float = 1.0,
) -> dict[str, float]:
    """接收已经计算好的目标/源梯度元组并应用一次 TSB 更新。

    正式训练使用此接口，把唯一源城市的样本等权梯度聚合后再统一过滤。
    """
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if len(trainable) != len(target_gradients) or len(trainable) != len(source_gradients):
        raise ValueError("gradient tuple length does not match trainable parameter count")
    return _apply(
        trainable,
        target_gradients,
        source_gradients,
        gamma_target=gamma_target,
        gamma_source=gamma_source,
        source_scale=source_scale,
    )


@torch.no_grad()
def apply_projected_gradients(
    parameters: Iterable[torch.nn.Parameter],
    target_gradients: tuple[torch.Tensor | None, ...],
    projected_source_gradients: tuple[torch.Tensor | None, ...],
    gamma_target: float,
    gamma_source: float,
    *,
    source_scale: float = 1.0,
) -> dict[str, float]:
    """应用已经由 MH-TSB 联合投影的源梯度，不进行第二次方向过滤。"""
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if (
        len(trainable) != len(target_gradients)
        or len(trainable) != len(projected_source_gradients)
    ):
        raise ValueError("gradient tuple length does not match trainable parameter count")
    if gamma_target <= 0 or gamma_source < 0:
        raise ValueError("invalid target/source learning rates")
    if not 0.0 <= source_scale <= 1.0:
        raise ValueError("source_scale must be in [0,1]")
    compared = 0
    for index, (parameter, target, source) in enumerate(
        zip(trainable, target_gradients, projected_source_gradients)
    ):
        if target is None and source is None:
            continue
        target_value = torch.zeros_like(parameter) if target is None else target
        source_value = torch.zeros_like(parameter) if source is None else source
        if (
            target_value.shape != parameter.shape
            or source_value.shape != parameter.shape
            or not torch.isfinite(target_value).all()
            or not torch.isfinite(source_value).all()
        ):
            raise RuntimeError(f"invalid projected gradient at parameter index {index}")
        parameter.add_(target_value, alpha=-gamma_target)
        parameter.add_(source_value, alpha=-(gamma_source * source_scale))
        if not torch.isfinite(parameter).all():
            raise RuntimeError(
                f"non-finite parameter after projected update at index {index}"
            )
        compared += 1
    return {
        "compared_tensors": float(compared),
        "source_scale": float(source_scale),
    }


def apply_tsb_update(
    parameters: Iterable[torch.nn.Parameter],
    target_loss: torch.Tensor,
    source_loss: torch.Tensor,
    gamma_target: float,
    gamma_source: float,
) -> dict[str, float]:
    """从两个标量损失内部计算梯度并立即应用 TSB 更新的便捷接口。

    目标梯度计算时保留计算图，随后再求源梯度；适用于目标/源损失仍在同一图中的
    简单调用。正式多源训练通常使用 ``apply_tsb_gradients``。
    """
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    target_gradients = _gradients(target_loss, trainable, retain_graph=True)
    source_gradients = _gradients(source_loss, trainable, retain_graph=False)
    return _apply(
        trainable,
        target_gradients,
        source_gradients,
        gamma_target=gamma_target,
        gamma_source=gamma_source,
    )
