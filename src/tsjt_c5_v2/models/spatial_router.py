"""固定 Key/Value Node Prompt Router。

该模块将共享 encoder 的完整六步输出通过大容量 MLP 压缩为单个节点 Query，
再对 48 组独立 Key/Value 专家进行 dense softmax 路由。模块不持有城市或节点 ID 参数。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixedKeyValueNodePromptRouter(nn.Module):
    """用完整六步编码对固定 48 个 K/V 专家进行 dense softmax 路由。"""

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        expert_count: int = 48,
        history: int = 6,
        key_dim: int = 64,
        value_dim: int = 1024,
        temperature: float = 0.2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if (
            hidden_dim != 32
            or expert_count != 48
            or history != 6
            or key_dim != 64
            or value_dim != 1024
        ):
            raise ValueError(
                "C5 spatial router requires D=32, K=48, T=6, key_dim=64 "
                "and value_dim=1024"
            )
        if not math.isfinite(float(temperature)) or float(temperature) <= 0:
            raise ValueError("spatial routing temperature must be finite and positive")
        if not math.isfinite(float(dropout)) or not 0 <= float(dropout) < 1:
            raise ValueError("spatial routing dropout must be in [0,1)")

        self.hidden_dim = int(hidden_dim)
        self.expert_count = int(expert_count)
        self.history = int(history)
        self.key_dim = int(key_dim)
        self.value_dim = int(value_dim)
        self.temperature = float(temperature)
        self.dropout = float(dropout)

        flattened_dim = history * hidden_dim
        self.query_mlp = nn.Sequential(
            nn.LayerNorm(flattened_dim),
            nn.Linear(flattened_dim, 256),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(128, key_dim),
            nn.LayerNorm(key_dim),
        )

        # 必须是 48 组独立 Parameter，不能合并成单个 Parameter。
        self.expert_keys = nn.ParameterList(
            nn.Parameter(torch.empty(key_dim)) for _ in range(expert_count)
        )
        self.expert_values = nn.ParameterList(
            nn.Parameter(torch.empty(value_dim)) for _ in range(expert_count)
        )
        self.expert_biases = nn.ParameterList(
            nn.Parameter(torch.zeros(())) for _ in range(expert_count)
        )
        for key in self.expert_keys:
            nn.init.normal_(key, std=key_dim ** -0.5)
        for value in self.expert_values:
            nn.init.normal_(value, std=value_dim ** -0.5)

        self.value_decoder = nn.Sequential(
            nn.LayerNorm(value_dim),
            nn.Linear(value_dim, 384),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(384, history * hidden_dim),
        )

    def query(self, encoded: torch.Tensor) -> torch.Tensor:
        """从完整六步时空编码生成单个 ``[B,N,64]`` Query。"""
        if encoded.ndim != 4 or encoded.shape[1] != self.history:
            raise ValueError("encoded must have shape [B,6,N,32]")
        if encoded.shape[-1] != self.hidden_dim:
            raise ValueError("encoded hidden dimension does not match router")
        z = encoded.permute(0, 2, 1, 3)
        return self.query_mlp(z.flatten(start_dim=2))

    def forward(self, encoded: torch.Tensor) -> dict[str, torch.Tensor]:
        query = self.query(encoded)
        keys = torch.stack(tuple(self.expert_keys), dim=0)
        values = torch.stack(tuple(self.expert_values), dim=0)
        biases = torch.stack(tuple(self.expert_biases), dim=0)
        logits = (
            torch.einsum(
                "bnd,kd->bnk",
                F.normalize(query, dim=-1),
                F.normalize(keys, dim=-1),
            )
            / self.temperature
            + biases
        )
        alpha = torch.softmax(logits, dim=-1)
        retrieved = torch.einsum("bnk,kv->bnv", alpha, values)
        prompt = self.value_decoder(retrieved).reshape(
            encoded.shape[0], encoded.shape[2], self.history, self.hidden_dim
        ).permute(0, 2, 1, 3)
        return {
            "prompt": prompt,
            "query": query,
            "alpha": alpha,
            "logits": logits,
            "retrieved": retrieved,
            "keys": keys,
            "values": values,
        }

    @staticmethod
    def _normalized_entropy(alpha: torch.Tensor) -> torch.Tensor:
        return -(alpha * alpha.clamp_min(1e-12).log()).sum(dim=-1) / math.log(
            alpha.shape[-1]
        )

    def domain_regularization(
        self, alpha: torch.Tensor, adjacency: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """返回可加入 target/source objective 的三项域相关正则。"""
        if alpha.ndim != 3 or alpha.shape[-1] != self.expert_count:
            raise ValueError("alpha must have shape [B,N,48]")
        load = alpha.mean(dim=(0, 1))
        balance = load.std(unbiased=False) / load.mean().clamp_min(1e-12)
        entropy = self._normalized_entropy(alpha)
        entropy_band = (
            F.relu(0.20 - entropy).square() + F.relu(entropy - 0.50).square()
        ).mean()
        graph_weight = adjacency.abs()
        if graph_weight.ndim == 2:
            graph_weight = graph_weight.unsqueeze(0).expand(alpha.shape[0], -1, -1)
        elif graph_weight.ndim == 3 and graph_weight.shape[0] == 1:
            graph_weight = graph_weight.expand(alpha.shape[0], -1, -1)
        if graph_weight.shape != alpha.shape[:2] + (alpha.shape[1],):
            raise ValueError("adjacency does not match spatial alpha")
        pair_distance = (alpha.unsqueeze(2) - alpha.unsqueeze(1)).square().sum(-1)
        continuity = (graph_weight * pair_distance).sum() / graph_weight.sum().clamp_min(
            1e-12
        )
        return {
            "spatial_balance_loss": balance,
            "spatial_entropy_loss": entropy_band,
            "spatial_graph_loss": continuity,
        }

    def value_diversity_loss(self, margin: float = 0.2) -> torch.Tensor:
        """独立 Value 正则；调用方不得把它并入 target/source TSB objective。"""
        values = torch.stack(tuple(self.expert_values), dim=0).flatten(1)
        normalized = F.normalize(values, dim=-1)
        cosine = normalized @ normalized.transpose(0, 1)
        mask = ~torch.eye(self.expert_count, device=cosine.device, dtype=torch.bool)
        return F.relu(cosine[mask].abs() - float(margin)).square().mean()

    @property
    def query_mlp_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.query_mlp.parameters())

    @property
    def expert_key_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.expert_keys)

    @property
    def expert_value_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.expert_values)

    @property
    def value_decoder_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.value_decoder.parameters())

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


__all__ = ["FixedKeyValueNodePromptRouter"]
