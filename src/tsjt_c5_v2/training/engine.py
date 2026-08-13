"""TSJT-C5 的本地 fixed-TSB 训练、数据组装与可复现运行工具。

本模块承担五类职责：运行环境/配置身份记录、双城数据组装、确定性 epoch loader、
单源梯度计算与 fixed TSB 更新，以及测试指标累计和 checkpoint 生命周期。
正式入口 ``tsjt_c5_v2.run`` 在此基础上增加 C5 协议和一次测试状态机。

训练中一个目标 batch 对应一个 logical update；源样本数由当前正式或 dev 配置明确
指定，先对每个样本的 ``H×N`` MAE 求均值，再对逻辑源 batch 等权平均。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tsjt_c5_v2.training.tsb import apply_tsb_gradients, filter_source_gradient
from tsjt_c5_v2.data.loaders import (
    build_source_train_validation_loaders,
    build_target_train_loader,
)
from tsjt_c5_v2.data.pipeline import ForecastMetricAccumulator, SpeedStats


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    """把 mapping 规范序列化后计算 SHA256，消除字典键顺序影响。"""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sampled_file_hash(path: Path, sample_bytes: int = 1 << 20) -> str:
    """用文件首尾各一段及文件长度生成低成本数据指纹。

    这用于记录运行所用大体积 ``.npy`` 的身份，不替代发布清单中的完整 SHA256。
    """
    digest = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as handle:
        digest.update(handle.read(sample_bytes))
        if size > sample_bytes:
            handle.seek(max(0, size - sample_bytes))
            digest.update(handle.read(sample_bytes))
    digest.update(str(size).encode("ascii"))
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    """先写同目录临时文件再原子替换目标 JSON，避免中断留下半文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_jsonl(path: Path, payloads: Sequence[Mapping[str, Any]]) -> None:
    """原子重写完整 JSONL；用于日志格式迁移，不用于逐 epoch 追加。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(
                json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """向逐 epoch JSONL 追加一条紧凑记录；每行都是独立合法 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _set_seed(seed: int) -> None:
    """同步设置 Python、NumPy、CPU/CUDA PyTorch 随机种子并启用确定性 cuDNN。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _rng_state() -> dict[str, Any]:
    """捕获所有随机数生成器状态，随 checkpoint 保存以支持精确恢复。"""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    """从 checkpoint 恢复 Python、NumPy、Torch 及可用 CUDA RNG 状态。"""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _resolve_device(requested: str) -> torch.device:
    """正式 C5 只允许 CUDA 0，绝不回退 CPU。"""
    if requested != "cuda:0":
        raise ValueError("formal C5 requires device='cuda:0'")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() != "0":
        raise ValueError(
            "formal C5 requires physical CUDA index 0; "
            "CUDA_VISIBLE_DEVICES must be unset or exactly '0'"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device 'cuda:0' was requested but is unavailable")
    return torch.device("cuda:0")


def _git_revision(root: Path) -> str | None:
    """尝试读取当前 Git commit；非 Git 目录或命令失败时返回 None。"""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _prepare_output(
    config_path: Path,
    config: dict[str, Any],
    device: torch.device,
    argv: Sequence[str],
) -> tuple[Path, str]:
    """创建/验证输出目录并记录完整启动元数据。

    ``resolved_config.json`` 是目录归属凭证；若已存在，其规范哈希必须与当前配置
    一致。每次启动都会追加 launches.jsonl，并更新 latest_launch.json。
    """
    output_dir = Path(config["run"]["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_hash = _canonical_hash(config)
    resolved = output_dir / "resolved_config.json"
    if resolved.exists():
        previous = json.loads(resolved.read_text(encoding="utf-8"))
        if _canonical_hash(previous) != config_hash:
            raise RuntimeError(
                f"output directory {output_dir} belongs to an incompatible config"
            )
    else:
        _atomic_json(resolved, config)
        shutil.copy2(config_path, output_dir / "launch_config.yaml")
    # 元数据足以定位 Python/PyTorch/CUDA/GPU 与启动命令，不包含训练数据本体。
    metadata: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "argv": list(argv),
        "cwd": os.getcwd(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "config_hash": config_hash,
        "config_path": str(config_path.resolve()),
        "git_revision": _git_revision(Path(__file__).resolve().parents[3]),
    }
    if device.type == "cuda":
        metadata.update(
            {
                "cuda": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(device),
            }
        )
    _append_jsonl(output_dir / "launches.jsonl", metadata)
    _atomic_json(output_dir / "latest_launch.json", metadata)
    return output_dir, config_hash


def _fingerprint_data(
    data_root: Path, cities: Iterable[str], output_dir: Path
) -> dict[str, Any]:
    """记录每个城市数据/邻接文件的绝对路径、形状和采样指纹。"""
    evidence: dict[str, Any] = {}
    for city in cities:
        dataset = data_root / city / "dataset.npy"
        adjacency = data_root / city / "matrix.npy"
        values = np.load(dataset, mmap_mode="r")
        graph = np.load(adjacency, mmap_mode="r")
        evidence[city] = {
            "dataset_path": str(dataset.resolve()),
            "dataset_shape": list(values.shape),
            "dataset_fingerprint": _sampled_file_hash(dataset),
            "adjacency_path": str(adjacency.resolve()),
            "adjacency_shape": list(graph.shape),
            "adjacency_fingerprint": _sampled_file_hash(adjacency),
        }
    _atomic_json(output_dir / "city_fingerprints.json", evidence)
    return evidence


def _epoch_loader(
    dataset: Any,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    """按 epoch 专属 seed 创建 loader，使恢复后样本顺序可重现。"""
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


def _source_allocation(source_cities: Sequence[str], logical_batch: int) -> dict[str, int]:
    """把逻辑源 batch 尽量均匀分给各城市，余数按配置顺序分配。

    C5 只有一个源城市，因此正式参数 124 会全部分配给该城市。
    """
    if not source_cities or logical_batch < len(source_cities):
        raise ValueError("logical source batch is too small")
    base, remainder = divmod(logical_batch, len(source_cities))
    return {
        city: base + int(index < remainder)
        for index, city in enumerate(source_cities)
    }


class _CyclingCursor:
    """可循环取样且能精确切出指定样本数的 DataLoader 游标。

    当某源城市数据较短时自动从头循环；若一次 loader batch 只消费了一部分，剩余
    样本放入 ``pending``，下次优先使用，避免丢样本或改变逻辑 batch 大小。
    """
    def __init__(self, loader: DataLoader) -> None:
        """绑定 loader、创建首个 iterator，并初始化 pending/cycle 计数。"""
        self.loader = loader
        self.iterator = iter(loader)
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None
        self.cycles = 0

    def _next(self) -> tuple[torch.Tensor, torch.Tensor]:
        """取得下一 batch；耗尽时重建 iterator 并增加循环计数。"""
        try:
            return next(self.iterator)
        except StopIteration:
            self.cycles += 1
            self.iterator = iter(self.loader)
            return next(self.iterator)

    def take(self, count: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """精确取得 ``count`` 个样本，可能跨 batch 或跨数据集循环边界。"""
        chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        remaining = count
        while remaining:
            x, y = self.pending if self.pending is not None else self._next()
            self.pending = None
            used = min(remaining, x.shape[0])
            chunks.append((x[:used], y[:used]))
            if used < x.shape[0]:
                self.pending = (x[used:], y[used:])
            remaining -= used
        return chunks


def _gradient_diagnostics(
    target: Sequence[torch.Tensor | None],
    source: Sequence[torch.Tensor | None],
    parameters: Sequence[torch.nn.Parameter],
    gamma_target: float,
    gamma_source: float,
    source_scale: float = 1.0,
) -> dict[str, float]:
    """在不修改参数的情况下计算目标/源/过滤源/最终更新的全局 L2 范数。

    同时按参数张量统计 TSB 冲突数。正式训练会将这里的冲突率与实际更新函数返回值
    交叉核对，防止诊断公式和应用公式发生漂移。
    """
    if not 0.0 <= source_scale <= 1.0:
        raise ValueError("source_scale must be in [0,1]")
    target_sq = source_sq = filtered_sq = update_sq = 0.0
    conflicts = compared = 0
    for parameter, target_gradient, source_gradient in zip(parameters, target, source):
        if target_gradient is None and source_gradient is None:
            continue
        tg = torch.zeros_like(parameter) if target_gradient is None else target_gradient
        sg = torch.zeros_like(parameter) if source_gradient is None else source_gradient
        filtered, parts = filter_source_gradient(tg, sg, check_finite=False)
        compared += 1
        conflicts += int(float(parts["dot"]) < 0)
        target_sq += float(tg.detach().double().square().sum())
        source_sq += float(sg.detach().double().square().sum())
        filtered_sq += float(filtered.detach().double().square().sum())
        update = gamma_target * tg + gamma_source * source_scale * filtered
        update_sq += float(update.detach().double().square().sum())
    return {
        "target_grad_norm": math.sqrt(target_sq),
        "source_grad_norm": math.sqrt(source_sq),
        "filtered_source_grad_norm": math.sqrt(filtered_sq),
        "scaled_filtered_source_grad_norm": source_scale * math.sqrt(filtered_sq),
        "update_norm": math.sqrt(update_sq),
        "compared_tensors": float(compared),
        "conflicting_tensors": float(conflicts),
        "conflict_ratio": conflicts / max(compared, 1),
    }


def _atomic_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    """用 ``torch.save`` 写临时文件后原子替换 checkpoint。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    config_hash: str,
    *,
    restore_rng: bool,
) -> dict[str, Any]:
    """加载 checkpoint，核对配置哈希，恢复模型并可选恢复 RNG 状态。"""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("config_hash") != config_hash:
        raise RuntimeError(f"checkpoint {path} is incompatible with active config")
    model.load_state_dict(payload["model"])
    if restore_rng:
        _restore_rng_state(payload["rng_state"])
    return payload


def _make_data(
    config: Mapping[str, Any], device: torch.device, output_dir: Path
) -> tuple[
    dict[str, DataLoader],
    torch.Tensor,
    SpeedStats,
    dict[str, Any],
    dict[str, DataLoader],
    dict[str, torch.Tensor],
    dict[str, Any],
    dict[str, DataLoader],
]:
    """按配置组装目标 loader、唯一源训练与验证 loader、邻接矩阵与协议记录。

    邻接矩阵提前移动到训练设备；DataLoader batch 仍在 CPU，并在循环中异步传输。
    C5 不包含 Dense Prompt Bank，因此数据组装不检查任何旧 prompt-bank 字段。
    """
    data = config["data"]
    run = config["run"]
    train = config["train"]
    root = Path(data["root"])
    target = data["target"]
    pin_memory = device.type == "cuda"
    # Stage 3 训练期只物化目标前两天；held-out official test 延迟到 final 固化后。
    target_train_loader, target_adjacency, stats, target_protocol = (
        build_target_train_loader(
            root,
            target["city"],
            batch_size=int(train["target_batch_size"]),
            seed=int(run["seed"]),
            train_days=int(target["train_days"]),
            train_stride=int(target["train_stride"]),
            num_workers=int(run.get("num_workers", 0)),
            pin_memory=pin_memory,
        )
    )
    target_loaders = {"train": target_train_loader}
    source_loaders: dict[str, DataLoader] = {}
    source_validation_loaders: dict[str, DataLoader] = {}
    source_adjacencies: dict[str, torch.Tensor] = {}
    source_protocols: dict[str, Any] = {}
    # 每个源城市有独立 seed、归一化统计和邻接图，但共享一个模型。
    for index, source in enumerate(data["sources"]):
        city = str(source["city"]).lower()
        loaders, adjacency, _, protocol = build_source_train_validation_loaders(
            root,
            city,
            batch_size=int(train["source_microbatch_size"]),
            seed=int(run["seed"]) + index + 1,
            stride=int(source.get("stride", 4)),
            train_ratio=float(source.get("train_ratio", 0.7)),
            val_ratio=float(source.get("val_ratio", 0.1)),
            num_workers=int(run.get("num_workers", 0)),
            pin_memory=pin_memory,
        )
        source_loaders[city] = loaders["train"]
        source_validation_loaders[city] = loaders["validation"]
        source_adjacencies[city] = adjacency.to(device)
        source_protocols[city] = protocol
    protocol = {"target": target_protocol, "sources": source_protocols}
    _atomic_json(output_dir / "protocol.json", protocol)
    return (
        target_loaders,
        target_adjacency.to(device),
        stats,
        target_protocol,
        source_loaders,
        source_adjacencies,
        source_protocols,
        source_validation_loaders,
    )


def _train_epoch(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """兼容入口；正式实现唯一委托给 ``training.stage3.train_epoch``。"""
    from tsjt_c5_v2.training.stage3 import train_epoch

    return train_epoch(*args, **kwargs)


def _evaluate_target_train_mae(
    model: torch.nn.Module,
    dataset: Any,
    adjacency: torch.Tensor,
    horizon: int,
    config: Mapping[str, Any],
    device: torch.device,
) -> float:
    """用 epoch 末固定权重在完整目标训练集上计算归一化 MAE。

    评估使用确定性、不打乱且不丢尾 batch 的 loader。``eval`` 模式关闭 dropout，
    并让 BatchNorm 使用 checkpoint 将保存的 running buffers；按元素累计可确保最后
    一个不完整 batch 得到正确权重。函数退出时恢复调用方原有的训练模式。
    """
    loader = _evaluation_loader(dataset, config, device)
    was_training = model.training
    absolute_error = 0.0
    element_count = 0
    model.eval()
    try:
        with torch.inference_mode():
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                prediction = model(x, adjacency, horizon=horizon)
                if prediction.shape != y.shape:
                    raise RuntimeError(
                        "target-train prediction and target shapes differ"
                    )
                if not torch.isfinite(prediction).all() or not torch.isfinite(y).all():
                    raise RuntimeError("non-finite target-train prediction or target")
                absolute_error += float((prediction - y).abs().sum())
                element_count += y.numel()
    finally:
        model.train(was_training)
    if element_count == 0:
        raise RuntimeError("target training loader produced no observations")
    mae = absolute_error / element_count
    if not math.isfinite(mae):
        raise RuntimeError("non-finite target-train MAE")
    return mae


def _evaluate_full_test(
    model: torch.nn.Module,
    loader: DataLoader,
    adjacency: torch.Tensor,
    stats: SpeedStats,
    horizon: int,
    device: torch.device,
    *,
    mape_epsilon: float = 1e-5,
) -> dict[str, Any]:
    """完整遍历正式测试 loader，并在原始速度单位累计逐步指标。

    除 MAE/MAPE 与 persistence 基线外，还记录归一化 L1、预测/标签均值标准差、
    元素总数和运行时间，用于发现预测坍缩或尺度错误。
    """
    started = time.perf_counter()
    accumulator = ForecastMetricAccumulator(horizon, stats, mape_epsilon)
    prediction_sum = prediction_sq = target_sum = target_sq = 0.0
    normalized_abs = 0.0
    element_count = 0
    model.eval()
    # 正式评估禁用 autograd；loader 的一次性访问约束由上层代理执行。
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            prediction = model(x, adjacency, horizon=horizon)
            if prediction.shape != y.shape:
                raise RuntimeError("test prediction and target shapes differ")
            if not torch.isfinite(prediction).all() or not torch.isfinite(y).all():
                raise RuntimeError("non-finite official-test prediction or target")
            normalized_abs += float((prediction - y).abs().sum())
            element_count += y.numel()
            accumulator.update(prediction, y, x[:, -1, :, 0])
            prediction_raw = stats.denormalize(prediction.detach().double())
            target_raw = stats.denormalize(y.detach().double())
            prediction_sum += float(prediction_raw.sum())
            prediction_sq += float(prediction_raw.square().sum())
            target_sum += float(target_raw.sum())
            target_sq += float(target_raw.square().sum())
    if element_count == 0:
        raise RuntimeError("full test loader produced no observations")
    prediction_mean = prediction_sum / element_count
    target_mean = target_sum / element_count
    return {
        "normalized_l1": normalized_abs / element_count,
        "metrics": accumulator.compute().as_dict(),
        "diagnostics": {
            "prediction_mean": prediction_mean,
            "prediction_std": max(
                prediction_sq / element_count - prediction_mean**2, 0.0
            )
            ** 0.5,
            "target_mean": target_mean,
            "target_std": max(target_sq / element_count - target_mean**2, 0.0)
            ** 0.5,
            "element_count": element_count,
        },
        "runtime_seconds": time.perf_counter() - started,
    }


def _evaluation_loader(
    dataset: Any, config: Mapping[str, Any], device: torch.device
) -> DataLoader:
    """创建不打乱、不丢尾 batch 的确定性评估 loader。"""
    return _epoch_loader(
        dataset,
        batch_size=int(config["evaluation"]["batch_size"]),
        seed=int(config["run"]["seed"]),
        shuffle=False,
        num_workers=int(config["run"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
