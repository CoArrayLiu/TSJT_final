"""V2 按预测步和物理尺度产生候选并执行不可绕过的混合解码。"""

from __future__ import annotations

import torch
import torch.nn as nn


class HorizonScaleMixtureDecoder(nn.Module):
    """用共享参数解码五尺度候选，再由逐 horizon ``alpha`` 直接混合。"""

    def __init__(
        self,
        input_channels: int,
        *,
        context_dim: int = 32,
        router_dim: int = 64,
        hidden_dim: int = 128,
        horizon_count: int = 6,
        scale_count: int = 5,
        hour_minutes: int,
    ) -> None:
        super().__init__()
        if min(input_channels, context_dim, router_dim, hidden_dim) <= 0:
            raise ValueError("decoder dimensions must be positive")
        if horizon_count != 6 or scale_count != 5:
            raise ValueError("V2 decoder requires six horizons and five scales")
        if hour_minutes not in (30, 60):
            raise ValueError("V2 forecast duration must be 30 or 60 minutes")
        self.canonical_steps = int(horizon_count)
        self.scale_count = int(scale_count)
        self.hour_minutes = int(hour_minutes)
        self.feature_projection = nn.Linear(input_channels, hidden_dim, bias=False)
        self.context_projection = nn.Linear(context_dim, hidden_dim, bias=False)
        self.horizon_projection = nn.Linear(router_dim, hidden_dim, bias=False)
        self.scale_projection = nn.Linear(router_dim, hidden_dim, bias=False)
        self.normalization = nn.LayerNorm(hidden_dim)
        self.shared_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            "_selection", torch.arange(horizon_count), persistent=False
        )

    def selection_indices(self, horizon: int) -> torch.Tensor:
        if int(horizon) != self.canonical_steps:
            raise ValueError("V2 predicts exactly six native steps")
        return self._selection

    def lead_minutes(self) -> torch.Tensor:
        return (self._selection + 1) * (self.hour_minutes // 6)

    def forward(
        self,
        features: torch.Tensor,
        horizon_scale_context: torch.Tensor,
        horizon_query: torch.Tensor,
        scale_keys: torch.Tensor,
        alpha: torch.Tensor,
        last_value: torch.Tensor,
        *,
        horizon: int = 6,
    ) -> dict[str, torch.Tensor]:
        """返回最终预测及完整五尺度候选，供 Oracle 与反事实诊断使用。"""
        if features.ndim != 4 or features.shape[-1] != 1:
            raise ValueError("decoder expects features with shape [B,C,N,1]")
        self.selection_indices(horizon)
        batch, _, nodes, _ = features.shape
        expected_context = (batch, nodes, self.canonical_steps, self.scale_count)
        if (
            horizon_scale_context.ndim != 5
            or horizon_scale_context.shape[:4] != expected_context
        ):
            raise ValueError("horizon_scale_context must have shape [B,N,6,5,D]")
        if horizon_query.shape[:3] != (batch, nodes, self.canonical_steps):
            raise ValueError("horizon_query must have shape [B,N,6,Dr]")
        if scale_keys.shape[0] != self.scale_count or scale_keys.ndim != 2:
            raise ValueError("scale_keys must have shape [5,Dr]")
        if alpha.shape != (batch, nodes, self.canonical_steps, self.scale_count):
            raise ValueError("alpha must have shape [B,N,6,5]")
        if last_value.shape != (batch, 1, nodes, 1):
            raise ValueError("last_value must have shape [B,1,N,1]")

        node_feature = features[..., 0].permute(0, 2, 1)
        base = self.feature_projection(node_feature)[:, :, None, None, :]
        context = self.context_projection(horizon_scale_context)
        horizon_value = self.horizon_projection(horizon_query)[:, :, :, None, :]
        scale_value = self.scale_projection(scale_keys)[None, None, None, :, :]
        hidden = self.normalization(base + context + horizon_value + scale_value)
        candidate_residual = self.shared_mlp(hidden)
        last = last_value[:, 0, :, 0][:, :, None, None, None]
        candidates = last + candidate_residual
        mixture = (alpha.unsqueeze(-1) * candidates).sum(dim=3)
        prediction = mixture.permute(0, 2, 1, 3)
        if not torch.isfinite(prediction).all():
            raise RuntimeError("non-finite horizon-scale mixture prediction")
        return {
            "prediction": prediction,
            "scale_candidates": candidates,
            "scale_candidate_residuals": candidate_residual,
        }


__all__ = ["HorizonScaleMixtureDecoder"]
