"""五尺度时间原型库、逐 horizon 检索器与预训练 Teacher。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_SCALES = ("30min", "1h", "3h", "6h", "12h")
SCALE_MINUTES = (30.0, 60.0, 180.0, 360.0, 720.0)


class MultiScaleTemporalBank(nn.Module):
    """从六步输入检索原型，并为每个原生预测步独立路由物理尺度。"""

    def __init__(
        self,
        hidden_dim: int = 32,
        bank_size: int = 32,
        bank_tokens: int = 8,
        temporal_dim: int = 128,
        retrieval_dim: int = 32,
        scales: Sequence[str] = DEFAULT_SCALES,
        temperature: float = 0.2,
        freeze_bank: bool = False,
        horizon_count: int = 6,
        router_dim: int = 64,
        router_heads: int = 4,
        forecast_minutes: int = 60,
        router_temperature_initial: float = 0.5,
        router_temperature_min: float = 0.1,
        router_temperature_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.scales = tuple(str(scale) for scale in scales)
        if self.scales != DEFAULT_SCALES:
            raise ValueError(f"Temporal Bank scales must be exactly {DEFAULT_SCALES}")
        if min(hidden_dim, bank_size, bank_tokens, temporal_dim, retrieval_dim) <= 0:
            raise ValueError("Temporal Bank dimensions must be positive")
        if horizon_count != 6 or router_dim <= 0 or router_dim % router_heads:
            raise ValueError("V2 requires H=6 and router_dim divisible by router_heads")
        if forecast_minutes not in (30, 60):
            raise ValueError("forecast_minutes must be 30 or 60")
        if not 0 < temperature:
            raise ValueError("prototype temperature must be positive")
        if not (
            0 < router_temperature_min
            < router_temperature_initial
            < router_temperature_max
        ):
            raise ValueError("invalid bounded router temperature configuration")

        self.hidden_dim = int(hidden_dim)
        self.bank_size = int(bank_size)
        self.bank_tokens = int(bank_tokens)
        self.temporal_dim = int(temporal_dim)
        self.temperature = float(temperature)
        self.horizon_count = int(horizon_count)
        self.router_dim = int(router_dim)
        self.forecast_minutes = int(forecast_minutes)
        self.router_temperature_min = float(router_temperature_min)
        self.router_temperature_max = float(router_temperature_max)
        scale_count = len(self.scales)

        self.bank = nn.Parameter(
            torch.empty(scale_count, bank_size, bank_tokens, temporal_dim),
            requires_grad=not freeze_bank,
        )
        nn.init.xavier_uniform_(self.bank)
        self.register_buffer("value_anchor", torch.empty(0), persistent=True)

        # Prototype retrieval beta keeps the original per-scale semantics.
        self.query_projections = nn.ModuleList(
            nn.Linear(hidden_dim, retrieval_dim, bias=False) for _ in self.scales
        )
        self.key_projections = nn.ModuleList(
            nn.Linear(temporal_dim, retrieval_dim, bias=False) for _ in self.scales
        )

        # Full-history residual plus horizon cross-attention form Q[B,N,H,Dr].
        self.history_projection = nn.Linear(hidden_dim, router_dim, bias=False)
        self.horizon_queries = nn.Parameter(torch.empty(horizon_count, router_dim))
        nn.init.normal_(self.horizon_queries, std=router_dim ** -0.5)
        self.lead_time_mlp = nn.Sequential(
            nn.Linear(1, router_dim), nn.GELU(), nn.Linear(router_dim, router_dim)
        )
        self.horizon_attention = nn.MultiheadAttention(
            router_dim, router_heads, dropout=0.0, batch_first=True
        )
        self.statistics_mlp = nn.Sequential(
            nn.LayerNorm(horizon_count * hidden_dim + 7),
            nn.Linear(horizon_count * hidden_dim + 7, router_dim * 2),
            nn.GELU(),
            nn.Linear(router_dim * 2, router_dim),
        )
        self.horizon_query_norm = nn.LayerNorm(router_dim)

        # Scale keys combine learned identity, physical duration and Bank content.
        self.learned_scale_keys = nn.Parameter(torch.empty(scale_count, router_dim))
        nn.init.normal_(self.learned_scale_keys, std=router_dim ** -0.5)
        self.scale_duration_mlp = nn.Sequential(
            nn.Linear(1, router_dim), nn.GELU(), nn.Linear(router_dim, router_dim)
        )
        self.bank_scale_projection = nn.Linear(temporal_dim, router_dim, bias=False)
        self.register_buffer(
            "scale_minutes",
            torch.tensor(SCALE_MINUTES, dtype=torch.float32),
            persistent=True,
        )
        lead_step = float(forecast_minutes) / float(horizon_count)
        self.register_buffer(
            "lead_minutes",
            torch.arange(1, horizon_count + 1, dtype=torch.float32) * lead_step,
            persistent=True,
        )
        ratio = (
            (router_temperature_initial - router_temperature_min)
            / (router_temperature_max - router_temperature_min)
        )
        self.router_temperature_logit = nn.Parameter(
            torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float32)
        )

        self.cross_query = nn.Linear(hidden_dim, temporal_dim, bias=False)
        self.cross_key = nn.Linear(temporal_dim, temporal_dim, bias=False)
        self.cross_value = nn.Linear(temporal_dim, temporal_dim, bias=False)
        self.output_projection = nn.Linear(temporal_dim, hidden_dim, bias=False)
        self.time_query_projection = nn.Linear(router_dim, hidden_dim, bias=False)

    def set_bank_trainable(self, trainable: bool) -> None:
        self.bank.requires_grad_(bool(trainable))

    @torch.no_grad()
    def freeze_value(self) -> None:
        self.bank.requires_grad_(False)
        self.bank.grad = None
        self.value_anchor = self.bank.detach().clone()

    @staticmethod
    def _tensor_hash(value: torch.Tensor) -> str:
        cpu = value.detach().cpu().contiguous().clone()
        digest = hashlib.sha256()
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(bytes(cpu.untyped_storage()))
        return digest.hexdigest()

    def assert_value_unchanged(self) -> None:
        if self.value_anchor.numel() == 0:
            raise RuntimeError("Temporal Bank Value anchor has not been captured")
        if self.bank.requires_grad or self.bank.grad is not None:
            raise RuntimeError("Temporal Bank Value entered Stage 3 gradients")
        if self.bank.shape != self.value_anchor.shape or self.bank.dtype != self.value_anchor.dtype:
            raise RuntimeError("Temporal Bank Value anchor identity changed")
        if not torch.equal(self.bank.detach(), self.value_anchor):
            raise RuntimeError("Temporal Bank Value changed during Stage 3")

    def frozen_value_audit(self) -> dict[str, object]:
        anchor_ready = self.value_anchor.numel() > 0
        changed = -1
        if anchor_ready and self.value_anchor.shape == self.bank.shape:
            changed = int(torch.count_nonzero(self.bank.detach() != self.value_anchor))
        return {
            "shape": list(self.bank.shape),
            "dtype": str(self.bank.dtype),
            "norm": float(self.bank.detach().float().norm()),
            "hash": self._tensor_hash(self.bank),
            "anchor_hash": self._tensor_hash(self.value_anchor) if anchor_ready else None,
            "changed_elements": changed,
            "requires_grad": bool(self.bank.requires_grad),
            "grad_is_none": self.bank.grad is None,
            "anchor_ready": anchor_ready,
        }

    @property
    def value_parameter_count(self) -> int:
        return self.bank.numel()

    @property
    def retrieval_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if name != "bank"
        )

    @torch.no_grad()
    def load_prototypes(self, prototypes: torch.Tensor) -> None:
        if prototypes.shape != self.bank.shape:
            raise ValueError(
                f"prototype shape must be {tuple(self.bank.shape)}, got {tuple(prototypes.shape)}"
            )
        self.bank.copy_(prototypes.to(device=self.bank.device, dtype=self.bank.dtype))

    @property
    def router_temperature(self) -> torch.Tensor:
        span = self.router_temperature_max - self.router_temperature_min
        return self.router_temperature_min + span * torch.sigmoid(
            self.router_temperature_logit
        )

    def _traffic_statistics(self, speed_history: torch.Tensor) -> torch.Tensor:
        if speed_history.ndim != 3 or speed_history.shape[1] != self.horizon_count:
            raise ValueError("speed_history must have shape [B,6,N]")
        speed = speed_history.permute(0, 2, 1)
        delta = speed[..., 1:] - speed[..., :-1]
        last_delta = delta[..., -1]
        mean_delta = delta.mean(dim=-1)
        time = torch.arange(
            self.horizon_count, device=speed.device, dtype=speed.dtype
        )
        centered = time - time.mean()
        slope = (speed * centered).sum(dim=-1) / centered.square().sum().clamp_min(1e-12)
        standard_deviation = speed.std(dim=-1, unbiased=False)
        value_range = speed.amax(dim=-1) - speed.amin(dim=-1)
        acceleration = delta[..., -1] - delta[..., -2]
        return torch.stack(
            (
                speed[..., -1],
                last_delta,
                mean_delta,
                slope,
                standard_deviation,
                value_range,
                acceleration,
            ),
            dim=-1,
        )

    def _horizon_queries(
        self, z: torch.Tensor, speed_history: torch.Tensor
    ) -> torch.Tensor:
        batch, nodes, steps, _ = z.shape
        history = self.history_projection(z).reshape(
            batch * nodes, steps, self.router_dim
        )
        lead = torch.log1p(self.lead_minutes).to(dtype=z.dtype).unsqueeze(-1)
        seed = self.horizon_queries + self.lead_time_mlp(lead)
        query = seed.unsqueeze(0).expand(batch * nodes, -1, -1)
        attended, _ = self.horizon_attention(
            query, history, history, need_weights=False
        )
        attended = attended.reshape(batch, nodes, self.horizon_count, self.router_dim)
        statistics = self._traffic_statistics(speed_history)
        flattened = torch.cat((z.flatten(start_dim=2), statistics), dim=-1)
        residual = self.statistics_mlp(flattened)[:, :, None, :]
        return self.horizon_query_norm(attended + residual + seed[None, None])

    def _scale_keys(self) -> torch.Tensor:
        duration = torch.log1p(self.scale_minutes).to(dtype=self.bank.dtype).unsqueeze(-1)
        bank_content = self.bank.mean(dim=(1, 2))
        return (
            self.learned_scale_keys
            + self.scale_duration_mlp(duration)
            + self.bank_scale_projection(bank_content)
        )

    def forward(
        self, encoded: torch.Tensor, speed_history: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if encoded.ndim != 4 or encoded.shape[1] != self.horizon_count:
            raise ValueError("encoded must have shape [B,6,N,D]")
        if encoded.shape[-1] != self.hidden_dim:
            raise ValueError("encoded hidden dimension does not match Temporal Bank")
        if speed_history.shape != encoded.shape[:3]:
            raise ValueError("speed_history must match encoded [B,6,N]")

        z = encoded.permute(0, 2, 1, 3)
        pooled = z.mean(dim=2)
        queries = torch.stack(
            [projection(pooled) for projection in self.query_projections], dim=2
        )
        bank_pooled = self.bank.mean(dim=2)
        keys = torch.stack(
            [
                projection(bank_pooled[index])
                for index, projection in enumerate(self.key_projections)
            ],
            dim=0,
        )
        logits = torch.einsum(
            "bnsr,skr->bnsk", F.normalize(queries, dim=-1), F.normalize(keys, dim=-1)
        ) / self.temperature
        beta = torch.softmax(logits, dim=-1)
        retrieved = torch.einsum("bnsk,skmd->bnsmd", beta, self.bank)

        query_tokens = self.cross_query(z)
        key_tokens = self.cross_key(retrieved)
        value_tokens = self.cross_value(retrieved)
        cross_logits = torch.einsum(
            "bntd,bnsmd->bntsm", query_tokens, key_tokens
        ) / (self.temporal_dim ** 0.5)
        cross_weights = torch.softmax(cross_logits, dim=-1)
        scale_context = torch.einsum(
            "bntsm,bnsmd->bntsd", cross_weights, value_tokens
        )
        scale_prompts_node_first = self.output_projection(scale_context)

        horizon_query = self._horizon_queries(z, speed_history)
        scale_keys = self._scale_keys()
        scale_logits = torch.einsum(
            "bnhr,sr->bnhs",
            F.normalize(horizon_query, dim=-1),
            F.normalize(scale_keys, dim=-1),
        ) / self.router_temperature
        alpha = torch.softmax(scale_logits, dim=-1)

        time_query = self.time_query_projection(horizon_query)
        time_logits = torch.einsum("bnhd,bntd->bnht", time_query, z) / (
            self.hidden_dim ** 0.5
        )
        time_attention = torch.softmax(time_logits, dim=-1)
        horizon_scale_context = torch.einsum(
            "bnht,bntsd->bnhsd", time_attention, scale_prompts_node_first
        )

        mean_alpha = alpha.mean(dim=2)
        prompt_node_first = torch.einsum(
            "bns,bntsd->bntd", mean_alpha, scale_prompts_node_first
        )
        temporal_prompt = prompt_node_first.permute(0, 2, 1, 3)
        scale_prompts = scale_prompts_node_first.permute(0, 2, 1, 3, 4)
        return {
            "prompt": temporal_prompt,
            "scale_prompts": scale_prompts,
            "alpha": alpha,
            "scale_logits": scale_logits,
            "beta": beta,
            "retrieved": retrieved,
            "cross_attention": cross_weights,
            "horizon_query": horizon_query,
            "scale_keys": scale_keys,
            "horizon_time_attention": time_attention,
            "horizon_scale_context": horizon_scale_context,
            "router_temperature": self.router_temperature,
        }
class MultiScaleTemporalTeacher(nn.Module):
    """共享时序编码器加尺度专属适配器的五尺度 Teacher。

    shared 分量学习跨尺度稳定交通动力学；specific 分量保留各物理历史尺度的
    独有模式。默认返回用于原型发现的合成 token，``return_parts=True`` 时同时
    暴露两类分量供 Stage 1 约束。
    """

    def __init__(
        self,
        input_dim: int = 3,
        temporal_dim: int = 128,
        bank_tokens: int = 8,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        scales: Sequence[str] = DEFAULT_SCALES,
    ) -> None:
        super().__init__()
        self.scales = tuple(str(scale) for scale in scales)
        if self.scales != DEFAULT_SCALES:
            raise ValueError(
                f"Temporal Teacher scales must be exactly {DEFAULT_SCALES}"
            )
        if temporal_dim % heads != 0:
            raise ValueError("temporal_dim must be divisible by heads")
        if bank_tokens <= 0 or layers <= 0:
            raise ValueError("bank_tokens and layers must be positive")
        self.input_dim = int(input_dim)
        self.temporal_dim = int(temporal_dim)
        self.bank_tokens = int(bank_tokens)
        self.shared_embedding = nn.Conv1d(
            input_dim, temporal_dim, kernel_size=3, padding=1
        )
        self.scale_adapters = nn.ModuleDict(
            {
                scale: nn.Linear(temporal_dim, temporal_dim, bias=False)
                for scale in self.scales
            }
        )
        layer = nn.TransformerEncoderLayer(
            d_model=temporal_dim,
            nhead=heads,
            dim_feedforward=temporal_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.shared_encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.shared_projection = nn.Linear(temporal_dim, temporal_dim, bias=False)
        bottleneck = max(temporal_dim // 4, 8)
        self.specific_adapters = nn.ModuleDict(
            {
                scale: nn.Sequential(
                    nn.Linear(temporal_dim, bottleneck),
                    nn.GELU(),
                    nn.Linear(bottleneck, temporal_dim),
                )
                for scale in self.scales
            }
        )
        self.scale_embeddings = nn.ParameterDict(
            {
                scale: nn.Parameter(torch.empty(temporal_dim))
                for scale in self.scales
            }
        )
        for embedding in self.scale_embeddings.values():
            nn.init.normal_(embedding, std=temporal_dim ** -0.5)
        self.output_norms = nn.ModuleDict(
            {scale: nn.LayerNorm(temporal_dim) for scale in self.scales}
        )

    def forward(
        self,
        histories: Mapping[str, torch.Tensor],
        *,
        return_parts: bool = False,
    ) -> dict[str, torch.Tensor] | dict[str, dict[str, torch.Tensor]]:
        """把各尺度 ``[B,Ls,N,C]`` 编码为 ``[B,N,M,Dt]``。"""
        if set(histories) != set(self.scales):
            raise ValueError(f"histories must contain exactly {self.scales}")
        tokens: dict[str, torch.Tensor] = {}
        shared_parts: dict[str, torch.Tensor] = {}
        specific_parts: dict[str, torch.Tensor] = {}
        for scale in self.scales:
            history = histories[scale]
            if history.ndim != 4 or history.shape[-1] != self.input_dim:
                raise ValueError(
                    f"{scale} history must have shape [B,L,N,{self.input_dim}]"
                )
            batch, steps, nodes, _ = history.shape
            sequence = history.permute(0, 2, 3, 1).reshape(
                batch * nodes, self.input_dim, steps
            )
            embedded = self.shared_embedding(sequence)
            pooled = F.adaptive_avg_pool1d(embedded, self.bank_tokens).transpose(1, 2)
            encoded = self.shared_encoder(self.scale_adapters[scale](pooled))
            shared = self.shared_projection(encoded)
            specific = self.specific_adapters[scale](encoded)
            combined = self.output_norms[scale](
                shared + specific + self.scale_embeddings[scale][None, None, :]
            )
            shape = (batch, nodes, self.bank_tokens, self.temporal_dim)
            tokens[scale] = combined.reshape(shape)
            shared_parts[scale] = shared.reshape(shape)
            specific_parts[scale] = specific.reshape(shape)
        if return_parts:
            return {
                "tokens": tokens,
                "shared": shared_parts,
                "specific": specific_parts,
            }
        return tokens


@torch.no_grad()
def discover_medoid_prototypes(
    teacher_tokens: Mapping[str, torch.Tensor],
    *,
    bank_size: int,
    iterations: int = 20,
    seed: int = 2025,
    scales: Sequence[str] = DEFAULT_SCALES,
    return_indices: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, list[int]]]:
    """在 pooled Teacher embedding 上聚类并返回真实 token medoid。

    每个输入可以是 ``[Q,M,Dt]``，也可以是 ``[B,N,M,Dt]``；后一种会展平样本
    与节点轴。聚类中心只用于分组，最终 Value 始终选自真实完整 token sequence，
    避免直接平均错位峰谷。默认返回形状为 ``[S,K,M,Dt]``；启用
    ``return_indices`` 时同时返回每个尺度在输入样本轴上的 K 个 medoid 索引。
    """
    scale_names = tuple(str(scale) for scale in scales)
    if set(teacher_tokens) != set(scale_names):
        raise ValueError(f"teacher_tokens must contain exactly {scale_names}")
    if bank_size <= 0 or iterations <= 0:
        raise ValueError("bank_size and iterations must be positive")

    prototypes: list[torch.Tensor] = []
    selected_indices: dict[str, list[int]] = {}
    for scale_index, scale in enumerate(scale_names):
        tokens = teacher_tokens[scale]
        if tokens.ndim == 4:
            tokens = tokens.flatten(0, 1)
        if tokens.ndim != 3:
            raise ValueError(f"{scale} tokens must have shape [Q,M,Dt]")
        if tokens.shape[0] < bank_size:
            raise ValueError(
                f"{scale} has {tokens.shape[0]} samples, fewer than K={bank_size}"
            )
        pooled = tokens.mean(dim=1).float()
        generator = torch.Generator(device="cpu").manual_seed(seed + scale_index)
        initial = torch.randperm(pooled.shape[0], generator=generator)[:bank_size]
        centroids = pooled.index_select(0, initial.to(pooled.device)).clone()
        for _ in range(iterations):
            distances = torch.cdist(pooled, centroids)
            assignments = distances.argmin(dim=1)
            updated = centroids.clone()
            empty_clusters: list[int] = []
            for cluster in range(bank_size):
                members = pooled[assignments == cluster]
                if members.numel() > 0:
                    updated[cluster] = members.mean(dim=0)
                else:
                    empty_clusters.append(cluster)
            # 空簇使用距离当前最近中心最远的不同样本重置，避免永久保留死中心。
            if empty_clusters:
                farthest = distances.min(dim=1).values.argsort(descending=True)
                reseeded: set[int] = set()
                for cluster in empty_clusters:
                    candidate = next(
                        int(index)
                        for index in farthest.tolist()
                        if int(index) not in reseeded
                    )
                    updated[cluster] = pooled[candidate]
                    reseeded.add(candidate)
            if torch.equal(updated, centroids):
                break
            centroids = updated
        # 重新分配后，每个非空 cluster 只能从自己的成员中选 medoid。成员集合互斥，
        # 因而不会像全局最近邻那样让两个 cluster 选中同一个样本。
        final_distances = torch.cdist(pooled, centroids)
        assignments = final_distances.argmin(dim=1)
        medoid_indices: list[int] = []
        empty_clusters = []
        for cluster in range(bank_size):
            member_indices = torch.where(assignments == cluster)[0]
            if member_indices.numel() == 0:
                empty_clusters.append(cluster)
                medoid_indices.append(-1)
                continue
            local = torch.cdist(
                centroids[cluster : cluster + 1],
                pooled.index_select(0, member_indices),
            )
            medoid_indices.append(int(member_indices[int(local.argmin())]))

        # 极端重复数据仍可能让重置中心在最终 tie-break 中成为空簇。此时从尚未使用
        # 的样本中选取离已有 medoid 最远者，显式保证 K 个不同样本索引。
        used = {index for index in medoid_indices if index >= 0}
        for cluster in empty_clusters:
            available = torch.tensor(
                [index for index in range(pooled.shape[0]) if index not in used],
                device=pooled.device,
                dtype=torch.long,
            )
            if available.numel() == 0:
                raise RuntimeError("cannot choose K distinct prototype samples")
            if used:
                used_tensor = torch.tensor(
                    sorted(used), device=pooled.device, dtype=torch.long
                )
                separation = torch.cdist(
                    pooled.index_select(0, available),
                    pooled.index_select(0, used_tensor),
                ).min(dim=1).values
                candidate = int(available[int(separation.argmax())])
            else:
                candidate = int(available[0])
            medoid_indices[cluster] = candidate
            used.add(candidate)
        if len(set(medoid_indices)) != bank_size:
            raise RuntimeError("medoid selection produced duplicate sample indices")
        index_tensor = torch.tensor(
            medoid_indices, device=tokens.device, dtype=torch.long
        )
        prototypes.append(tokens.index_select(0, index_tensor))
        selected_indices[scale] = medoid_indices
    result = torch.stack(prototypes, dim=0)
    return (result, selected_indices) if return_indices else result


__all__ = [
    "DEFAULT_SCALES",
    "discover_medoid_prototypes",
    "MultiScaleTemporalBank",
    "MultiScaleTemporalTeacher",
]
