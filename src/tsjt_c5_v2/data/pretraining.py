"""严格限制在单个时间 split 内的 C5 五尺度预训练滑窗。"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from tsjt_c5_v2.data.pipeline import TimeRange


def physical_scale_steps(sample_minutes: int) -> dict[str, int]:
    """把 30min/1h/3h/6h/12h 转换为当前城市的原生时间步数。"""
    if sample_minutes <= 0 or 30 % sample_minutes != 0:
        raise ValueError("sample_minutes must be a positive divisor of 30")
    per_half_hour = 30 // sample_minutes
    return {
        "30min": per_half_hour,
        "1h": per_half_hour * 2,
        "3h": per_half_hour * 6,
        "6h": per_half_hour * 12,
        "12h": per_half_hour * 24,
    }


class MultiScalePretrainingDataset(
    Dataset[tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]]
):
    """同步返回正式六步 query、五种长历史及未来标签。

    所有输入和标签必须完整包含在 ``time_range`` 内，因此本数据集应只接收源城市
    训练范围。Teacher 能看到长历史，Student query 始终只包含正式的六步输入。
    """

    def __init__(
        self,
        features: np.ndarray,
        time_range: TimeRange,
        *,
        sample_minutes: int,
        query_history: int = 6,
        horizon: int = 6,
        stride: int = 1,
    ) -> None:
        if features.ndim != 3 or features.shape[-1] != 3:
            raise ValueError("features must have shape [T,N,3]")
        if time_range.end > features.shape[0]:
            raise ValueError("time range extends past feature data")
        if min(query_history, horizon, stride) <= 0:
            raise ValueError("query_history, horizon, and stride must be positive")
        self.features = features
        self.time_range = time_range
        self.query_history = int(query_history)
        self.horizon = int(horizon)
        self.scale_steps = physical_scale_steps(sample_minutes)
        max_history = max(max(self.scale_steps.values()), self.query_history)
        first_forecast = time_range.start + max_history
        last_forecast = time_range.end - horizon
        if first_forecast > last_forecast:
            raise ValueError("time range is too short for 12h history and forecast")
        self.forecast_indices = tuple(
            range(first_forecast, last_forecast + 1, stride)
        )

    def __len__(self) -> int:
        return len(self.forecast_indices)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        forecast = self.forecast_indices[index]
        query = np.asarray(
            self.features[forecast - self.query_history : forecast],
            dtype=np.float32,
        )
        histories = {
            scale: torch.from_numpy(
                np.asarray(
                    self.features[forecast - steps : forecast], dtype=np.float32
                )
            )
            for scale, steps in self.scale_steps.items()
        }
        target = np.asarray(
            self.features[forecast : forecast + self.horizon, :, 0:1],
            dtype=np.float32,
        )
        return torch.from_numpy(query), histories, torch.from_numpy(target)


__all__ = ["MultiScalePretrainingDataset", "physical_scale_steps"]
