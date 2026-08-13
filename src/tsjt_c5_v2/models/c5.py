"""TSJT-C5-v2 三阶段 Temporal–Spatial Prompt 正式模型。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import (
    DynamicGraphWaveNetTrunk,
    SpatioTemporalPatternEncoder,
    prompt_knowledge_graph,
)
from .decoder import HorizonScaleMixtureDecoder
from .spatial_router import FixedKeyValueNodePromptRouter
from .temporal_bank import MultiScaleTemporalBank


class _RMSNorm(nn.Module):
    """兼容项目固定 PyTorch 版本的无 bias RMSNorm。"""

    def __init__(self, dimension: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        inverse_rms = torch.rsqrt(
            value.float().square().mean(dim=-1, keepdim=True) + self.eps
        ).to(dtype=value.dtype)
        return value * inverse_rms * self.weight


class TSJTC5V2(nn.Module):
    """共享一个 encoder 的固定 Temporal Value 与 K/V 空间路由模型。"""

    _CONTEXT_EPS = 1e-5
    def __init__(
        self,
        *,
        input_dim: int = 3,
        hidden_dim: int = 32,
        heads: int = 4,
        dropout: float = 0.1,
        canonical_history: int = 6,
        forecast_minutes: int = 60,
        gwn_residual_channels: int = 32,
        gwn_dilation_channels: int = 32,
        gwn_skip_channels: int = 64,
        gwn_end_channels: int = 128,
        gwn_blocks: int = 2,
        gwn_layers: int = 2,
        gwn_kernel_size: int = 2,
        diffusion_order: int = 2,
        use_reverse_support: bool = True,
        cprr_cap: float = 0.5,
        temporal_bank_size: int = 32,
        temporal_bank_tokens: int = 8,
        temporal_bank_dim: int = 128,
        temporal_retrieval_dim: int = 32,
        temporal_temperature: float = 0.2,
        horizon_router_dim: int = 64,
        horizon_router_heads: int = 4,
        horizon_router_temperature_initial: float = 0.5,
        horizon_router_temperature_min: float = 0.1,
        horizon_router_temperature_max: float = 1.0,
        prompt_spatial_gate_initial: float = 0.7,
        prompt_temporal_gate_initial: float = 0.3,
        spatial_expert_count: int = 48,
        spatial_key_dim: int = 64,
        spatial_value_dim: int = 1024,
        spatial_temperature: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim != 3 or canonical_history != 6 or hidden_dim != 32:
            raise ValueError("C5 requires input_dim=3, history=6 and hidden_dim=32")
        if forecast_minutes not in (30, 60):
            raise ValueError("forecast_minutes must be 30 or 60")
        if not isinstance(use_reverse_support, bool):
            raise TypeError("use_reverse_support must be a boolean")
        if isinstance(cprr_cap, bool):
            raise TypeError("cprr_cap must be a finite positive float")
        cap = float(cprr_cap)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("cprr_cap must be a finite positive float")
        self.forecast_minutes = int(forecast_minutes)
        self.cprr_cap = cap
        # 唯一共享 encoder；temporal 与 spatial 分支都只读取这一个输出。
        self.encoder = SpatioTemporalPatternEncoder(
            input_dim, hidden_dim, heads, dropout, canonical_history
        )
        self.temporal_bank = MultiScaleTemporalBank(
            hidden_dim=hidden_dim,
            bank_size=temporal_bank_size,
            bank_tokens=temporal_bank_tokens,
            temporal_dim=temporal_bank_dim,
            retrieval_dim=temporal_retrieval_dim,
            temperature=temporal_temperature,
            freeze_bank=True,
            horizon_count=6,
            router_dim=horizon_router_dim,
            router_heads=horizon_router_heads,
            forecast_minutes=forecast_minutes,
            router_temperature_initial=horizon_router_temperature_initial,
            router_temperature_min=horizon_router_temperature_min,
            router_temperature_max=horizon_router_temperature_max,
        )
        self.spatial_router = FixedKeyValueNodePromptRouter(
            hidden_dim=hidden_dim,
            expert_count=spatial_expert_count,
            history=canonical_history,
            key_dim=spatial_key_dim,
            value_dim=spatial_value_dim,
            temperature=spatial_temperature,
            dropout=dropout,
        )
        if not 0.0 < prompt_spatial_gate_initial < 1.0:
            raise ValueError("prompt_spatial_gate_initial must be in (0,1)")
        if not 0.0 < prompt_temporal_gate_initial < 1.0:
            raise ValueError("prompt_temporal_gate_initial must be in (0,1)")
        self.spatial_prompt_norm = _RMSNorm(hidden_dim)
        self.temporal_prompt_norm = _RMSNorm(hidden_dim)
        self.spatial_prompt_gate_logit = nn.Parameter(
            torch.tensor(
                math.log(
                    prompt_spatial_gate_initial
                    / (1.0 - prompt_spatial_gate_initial)
                )
            )
        )
        self.temporal_prompt_gate_logit = nn.Parameter(
            torch.tensor(
                math.log(
                    prompt_temporal_gate_initial
                    / (1.0 - prompt_temporal_gate_initial)
                )
            )
        )

        self.trunk = DynamicGraphWaveNetTrunk(
            input_dim + hidden_dim,
            gwn_residual_channels,
            gwn_dilation_channels,
            gwn_skip_channels,
            gwn_blocks,
            gwn_layers,
            gwn_kernel_size,
            diffusion_order,
            dropout,
            use_reverse_support,
        )
        self.end_projection = nn.Conv2d(gwn_skip_channels, gwn_end_channels, (1, 1))
        self.output_decoder = HorizonScaleMixtureDecoder(
            input_channels=gwn_end_channels,
            context_dim=hidden_dim,
            router_dim=horizon_router_dim,
            hidden_dim=gwn_end_channels,
            hour_minutes=forecast_minutes,
        )
        self.cprr_readout = nn.Linear(hidden_dim, 6)
        nn.init.zeros_(self.cprr_readout.weight)
        nn.init.zeros_(self.cprr_readout.bias)

    @property
    def temporal_bank_frozen(self) -> bool:
        return not self.temporal_bank.bank.requires_grad

    def freeze_temporal_value(self) -> None:
        self.temporal_bank.freeze_value()

    def set_temporal_value_trainable(self, trainable: bool) -> None:
        self.temporal_bank.set_bank_trainable(trainable)

    def enter_stage2_retrieval(self) -> None:
        """像 C5 base 一样启用完整模型，并细化 Temporal Value。"""
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    def enter_stage3_transfer(self) -> None:
        """启用完整正式模型，但保持选中的 Temporal Value 冻结。"""
        for parameter in self.parameters():
            parameter.requires_grad_(True)
        self.freeze_temporal_value()

    def stage2_retrieval_named_parameters(
        self, *, include_value: bool = True
    ) -> tuple[tuple[str, nn.Parameter], ...]:
        result = tuple(
            (name, parameter)
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and (include_value or name != "temporal_bank.bank")
        )
        return result

    def assert_temporal_value_unchanged(self) -> None:
        self.temporal_bank.assert_value_unchanged()
        if any(parameter is self.temporal_bank.bank for parameter in self.stage3_parameters()):
            raise RuntimeError("Temporal Bank Value appears in Stage 3 parameters")

    def stage3_named_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        return tuple(
            (name, parameter)
            for name, parameter in self.named_parameters()
            if parameter.requires_grad and name != "temporal_bank.bank"
        )

    def stage3_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(parameter for _, parameter in self.stage3_named_parameters())

    @classmethod
    def cprr_context(cls, prompts: torch.Tensor) -> torch.Tensor:
        if prompts.ndim != 4 or prompts.shape[-1] != 32:
            raise ValueError("CPRR prompts must have shape [B,T,N,32]")
        centered = prompts[:, -1] - prompts.mean(dim=1)
        return F.layer_norm(
            centered, (32,), weight=None, bias=None, eps=cls._CONTEXT_EPS
        )

    def cprr_delta(
        self, prompts: torch.Tensor, horizon: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.cprr_context(prompts)
        logits = self.cprr_readout(context).permute(0, 2, 1).unsqueeze(-1)
        canonical_delta = self.cprr_cap * torch.tanh(logits / self.cprr_cap)
        indices = self.output_decoder.selection_indices(horizon).to(logits.device)
        return (
            canonical_delta.index_select(1, indices),
            canonical_delta,
            logits,
            context,
        )

    @property
    def cprr_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.cprr_readout.parameters())

    def architecture_report(self) -> dict[str, int | float | bool]:
        return {
            "shared_encoder_count": 1,
            "temporal_value_parameters": self.temporal_bank.value_parameter_count,
            "temporal_retrieval_parameters": self.temporal_bank.retrieval_parameter_count,
            "spatial_router_parameters": self.spatial_router.parameter_count,
            "spatial_query_mlp_parameters": (
                self.spatial_router.query_mlp_parameter_count
            ),
            "spatial_expert_key_parameters": (
                self.spatial_router.expert_key_parameter_count
            ),
            "spatial_expert_value_parameters": (
                self.spatial_router.expert_value_parameter_count
            ),
            "spatial_value_decoder_parameters": (
                self.spatial_router.value_decoder_parameter_count
            ),
            "prompt_fusion_parameters": (
                sum(p.numel() for p in self.spatial_prompt_norm.parameters())
                + sum(p.numel() for p in self.temporal_prompt_norm.parameters())
                + self.spatial_prompt_gate_logit.numel()
                + self.temporal_prompt_gate_logit.numel()
            ),
            "horizon_decoder_parameters": sum(
                parameter.numel() for parameter in self.output_decoder.parameters()
            ),
            "cprr_parameters": self.cprr_parameter_count,
            "temporal_value_frozen": self.temporal_bank_frozen,
            "total_parameters": sum(parameter.numel() for parameter in self.parameters()),
        }

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        horizon: int | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 6 or x.shape[-1] != 3:
            raise ValueError("x must have shape [B,6,N,3]")
        output_horizon = 6 if horizon is None else int(horizon)
        if output_horizon != 6:
            raise ValueError("C5 predicts exactly six native steps")

        encoded = self.encoder(x, adjacency)
        temporal = self.temporal_bank(encoded, x[..., 0])
        spatial = self.spatial_router(encoded)
        temporal_prompt = temporal["prompt"]
        spatial_prompt = spatial["prompt"]
        normalized_spatial = self.spatial_prompt_norm(spatial_prompt)
        normalized_temporal = self.temporal_prompt_norm(temporal_prompt)
        spatial_gate = torch.sigmoid(self.spatial_prompt_gate_logit)
        temporal_gate = torch.sigmoid(self.temporal_prompt_gate_logit)
        joint_prompt = (
            spatial_gate * normalized_spatial
            + temporal_gate * normalized_temporal
        )
        fusion_delta = joint_prompt - normalized_spatial
        knowledge_graph = prompt_knowledge_graph(
            normalized_spatial.permute(0, 2, 1, 3)
        )

        augmented = torch.cat((x, joint_prompt), dim=-1)
        trunk_features = self.trunk(augmented, knowledge_graph)
        features = F.relu(self.end_projection(trunk_features[..., -1:]))
        decoded = self.output_decoder(
            features,
            temporal["horizon_scale_context"],
            temporal["horizon_query"],
            temporal["scale_keys"],
            temporal["alpha"],
            x[:, -1:, :, 0:1],
            horizon=output_horizon,
        )
        baseline_prediction = decoded["prediction"]
        delta, canonical_delta, logits, context = self.cprr_delta(
            spatial_prompt, output_horizon
        )
        prediction = baseline_prediction + delta
        if not return_aux:
            return prediction

        last_value = x[:, -1:, :, 0:1]
        decoder_residual = baseline_prediction - last_value
        delta_rms = delta.float().square().mean().sqrt()
        decoder_rms = decoder_residual.float().square().mean().sqrt()
        return {
            "prediction": prediction,
            "baseline_prediction": baseline_prediction,
            "encoded": encoded,
            "prompts": joint_prompt,
            "temporal_prompt": temporal_prompt,
            "spatial_prompt": spatial_prompt,
            "joint_prompt": joint_prompt,
            "prompt_fusion_delta": fusion_delta,
            "knowledge_graph": knowledge_graph,
            "trunk_features": trunk_features,
            "temporal_alpha": temporal["alpha"],
            "temporal_scale_logits": temporal["scale_logits"],
            "temporal_beta": temporal["beta"],
            "temporal_scale_prompts": temporal["scale_prompts"],
            "temporal_retrieved": temporal["retrieved"],
            "temporal_cross_attention": temporal["cross_attention"],
            "temporal_horizon_query": temporal["horizon_query"],
            "temporal_scale_keys": temporal["scale_keys"],
            "temporal_horizon_time_attention": temporal[
                "horizon_time_attention"
            ],
            "temporal_horizon_scale_context": temporal[
                "horizon_scale_context"
            ],
            "temporal_router_temperature": temporal["router_temperature"],
            "temporal_scale_candidates": decoded["scale_candidates"],
            "temporal_scale_candidate_residuals": decoded[
                "scale_candidate_residuals"
            ],
            "spatial_prompt_gate": spatial_gate,
            "temporal_prompt_gate": temporal_gate,
            "spatial_alpha": spatial["alpha"],
            "spatial_logits": spatial["logits"],
            "spatial_retrieved": spatial["retrieved"],
            "spatial_query": spatial["query"],
            "last_value": last_value,
            "decoder_residual": decoder_residual,
            "cprr_context": context,
            "cprr_canonical_logits": logits,
            "cprr_canonical_delta": canonical_delta,
            "cprr_delta": delta,
            "cprr_delta_rms": delta_rms,
            "cprr_decoder_residual_rms": decoder_rms,
            "cprr_delta_to_decoder_rms_ratio": delta_rms / decoder_rms.clamp_min(1e-12),
        }


__all__ = ["TSJTC5V2"]
