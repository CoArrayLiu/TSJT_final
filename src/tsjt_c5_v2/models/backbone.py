"""C5 使用的节点无关时空编码、动态图与 Graph WaveNet 主干。"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


MAX_TEMPORAL_ATTENTION_BATCH = 65535


def _as_batched_adjacency(
    adjacency: torch.Tensor, batch_size: int, node_count: int
) -> torch.Tensor:
    """把 ``[N,N]`` 或 ``[1,N,N]`` 邻接矩阵扩展为 ``[B,N,N]``。

    若输入已经是 batch 邻接矩阵，则要求 batch 大小与特征一致。这里只使用
    ``expand`` 创建视图，不复制每个 batch 的邻接数据。
    """
    if adjacency.ndim == 2:
        if adjacency.shape != (node_count, node_count):
            raise ValueError("adjacency node dimensions do not match x")
        return adjacency.unsqueeze(0).expand(batch_size, -1, -1)
    if adjacency.ndim != 3 or adjacency.shape[-2:] != (node_count, node_count):
        raise ValueError("adjacency must have shape [N,N] or [B,N,N]")
    if adjacency.shape[0] == 1:
        return adjacency.expand(batch_size, -1, -1)
    if adjacency.shape[0] != batch_size:
        raise ValueError("batched adjacency must have the same batch size as x")
    return adjacency


def _row_normalize(
    adjacency: torch.Tensor, *, add_self_loops: bool, signed: bool = False
) -> torch.Tensor:
    """对邻接矩阵逐行归一化，可选自环与有符号度数。

    prompt cosine graph 可能包含负边，因此 ``signed=True`` 时用绝对边权计算度数，
    但保留原边权符号参与消息传播。
    """
    if add_self_loops:
        identity = torch.eye(
            adjacency.shape[-1], device=adjacency.device, dtype=adjacency.dtype
        )
        adjacency = adjacency + identity
    degree_source = adjacency.abs() if signed else adjacency
    degree = degree_source.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return adjacency / degree


class DynamicGraphLayer(nn.Module):
    """处理 ``[B,T,N,D]`` 特征的节点数无关图层。

    输出是节点自身线性投影与归一化邻居聚合投影之和；参数维度只依赖特征通道，
    所以同一层可以跨不同节点数量的城市共享。
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """创建分别作用于自身特征与邻居特征的两个线性映射。"""
        super().__init__()
        self.self_projection = nn.Linear(input_dim, output_dim)
        self.neighbor_projection = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """按 ``A_norm @ X`` 聚合邻居，保持 batch 和时间轴不变。"""
        graph = _as_batched_adjacency(adjacency, x.shape[0], x.shape[2])
        graph = _row_normalize(graph, add_self_loops=True)
        neighbors = torch.einsum("bij,btjd->btid", graph, x)
        return self.self_projection(x) + self.neighbor_projection(neighbors)


class SpatioTemporalPatternEncoder(nn.Module):
    """空间专家共享的时空模式编码器：GNN → 时间注意力 → GNN。

    两个子层均使用残差、dropout 和 LayerNorm。时间注意力对每个节点独立进行，
    即先把 ``[B,T,N,D]`` 重排成 ``[B*N,T,D]``，不会混合不同节点。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        heads: int,
        dropout: float,
        canonical_steps: int = 6,
    ) -> None:
        """初始化输入投影、可学习规范时间嵌入、两层图层和多头时间注意力。"""
        super().__init__()
        self.canonical_steps = canonical_steps
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.temporal_embedding = nn.Parameter(
            torch.empty(1, canonical_steps, 1, hidden_dim)
        )
        nn.init.trunc_normal_(self.temporal_embedding, std=0.02)
        self.graph_1 = DynamicGraphLayer(hidden_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.graph_2 = DynamicGraphLayer(hidden_dim, hidden_dim)
        self.norm_2 = nn.LayerNorm(hidden_dim)

    def _temporal_embedding(self, time_steps: int) -> torch.Tensor:
        """将规范六步时间嵌入线性插值到当前输入长度。"""
        embedding = self.temporal_embedding
        if time_steps == self.canonical_steps:
            return embedding
        # 只插值物理小时对应的时间轴，不改变 batch/节点广播轴和特征维。
        values = embedding[:, :, 0].transpose(1, 2)
        values = F.interpolate(
            values, size=time_steps, mode="linear", align_corners=False
        )
        return values.transpose(1, 2).unsqueeze(2)

    def _temporal_attention(self, sequence: torch.Tensor) -> torch.Tensor:
        """分块执行节点独立的时间 self-attention。

        CUDA efficient-attention 的 batch grid 上限为 65535。深圳源
        城市会产生 ``124*627=77748`` 条独立时间序列，因此沿第 0 轴
        分块。每条序列的 attention 不依赖其他样本或节点，拼接后与未分块
        的语义相同，且保留 efficient-attention 后端。
        """

        if sequence.ndim != 3:
            raise ValueError("temporal attention input must have shape [B*N,T,D]")
        attended_chunks = [
            self.attention(chunk, chunk, chunk, need_weights=False)[0]
            for chunk in sequence.split(MAX_TEMPORAL_ATTENTION_BATCH, dim=0)
        ]
        return torch.cat(attended_chunks, dim=0)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """编码 ``[B,T,N,C]``，返回 ``[B,T,N,D]`` 时空模式。"""
        # z0 同时包含观测特征投影和物理时间位置编码。
        z0 = self.input_projection(x) + self._temporal_embedding(x.shape[1])
        graph_features = self.graph_1(z0, adjacency)
        b, t, n, d = graph_features.shape
        # 将每个“样本-节点”视作一条独立长度 T 的序列执行 self-attention。
        sequence = graph_features.permute(0, 2, 1, 3).reshape(b * n, t, d)
        attended = self._temporal_attention(sequence)
        attended = attended.reshape(b, n, t, d).permute(0, 2, 1, 3)
        z2 = self.norm_1(z0 + self.dropout(attended))
        return self.norm_2(z2 + self.dropout(self.graph_2(z2, adjacency)))



def prompt_knowledge_graph(prompts: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """按论文 Equation (7) 用 prompt 的 Frobenius 余弦相似度建图。

    输入 ``[B,N,T,D]`` 先把 ``T,D`` 展平，再计算节点两两余弦，输出动态邻接矩阵
    ``[B,N,N]``。每个样本都有自己的图。
    """

    if prompts.ndim != 4:
        raise ValueError("prompts must have shape [B,N,T,D]")
    flat = prompts.flatten(start_dim=2)
    normalized = F.normalize(flat, p=2, dim=-1, eps=eps)
    return normalized @ normalized.transpose(-1, -2)



class DynamicDiffusionGraphConv(nn.Module):
    """支持 batch 动态邻接矩阵的 Graph WaveNet 扩散卷积。

    对每个 support 累计 1 到 ``order`` 阶图传播结果，与原输入沿通道拼接后通过
    ``1×1`` 卷积融合。
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        support_count: int,
        order: int,
        dropout: float,
    ) -> None:
        """根据 support 数量与扩散阶数计算拼接后的输入通道数。"""
        super().__init__()
        self.order = order
        self.dropout = dropout
        expanded_channels = input_channels * (1 + support_count * order)
        self.projection = nn.Conv2d(expanded_channels, output_channels, (1, 1))

    @staticmethod
    def _nconv(x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        """执行节点维图传播：``[B,C,N,T] × [B,N,N]``。"""
        return torch.einsum("bcnt,bnm->bcmt", x, support)

    def forward(
        self, x: torch.Tensor, supports: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """生成多阶扩散特征，投影回输出通道并施加 dropout。"""
        features = [x]
        for support in supports:
            propagated = self._nconv(x, support)
            features.append(propagated)
            for _ in range(2, self.order + 1):
                propagated = self._nconv(propagated, support)
                features.append(propagated)
        output = self.projection(torch.cat(features, dim=1))
        return F.dropout(output, self.dropout, training=self.training)


class DynamicGraphWaveNetTrunk(nn.Module):
    """不含固定节点参数的门控空洞 Graph WaveNet 主干。

    每层先通过 tanh/sigmoid 门控时间卷积提取多尺度模式，再进行动态扩散图卷积，
    同时把 skip 分支对齐到当前时间宽度后累加。所有参数只依赖通道数，因此源
    城市和目标城市可以共享同一主干。
    """

    def __init__(
        self,
        input_dim: int,
        residual_channels: int,
        dilation_channels: int,
        skip_channels: int,
        blocks: int,
        layers: int,
        kernel_size: int,
        diffusion_order: int,
        dropout: float,
        use_reverse_support: bool = True,
    ) -> None:
        """按 blocks×layers 构造指数增长 dilation，并计算总感受野。"""
        super().__init__()
        if blocks <= 0 or layers <= 0 or kernel_size <= 1:
            raise ValueError("blocks/layers must be positive and kernel_size > 1")
        self.start_conv = nn.Conv2d(input_dim, residual_channels, (1, 1))
        self.use_reverse_support = use_reverse_support
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        receptive_field = 1
        for _ in range(blocks):
            dilation = 1
            for _ in range(layers):
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        (1, kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        (1, kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.skip_convs.append(
                    nn.Conv2d(dilation_channels, skip_channels, (1, 1))
                )
                self.graph_convs.append(
                    DynamicDiffusionGraphConv(
                        dilation_channels,
                        residual_channels,
                        support_count=2 if use_reverse_support else 1,
                        order=diffusion_order,
                        dropout=dropout,
                    )
                )
                self.norms.append(nn.BatchNorm2d(residual_channels))
                receptive_field += (kernel_size - 1) * dilation
                dilation *= 2
        self.receptive_field = receptive_field

    def forward(
        self, x: torch.Tensor, knowledge_graph: torch.Tensor
    ) -> torch.Tensor:
        """处理 ``[B,T,N,C]``，输出 Graph WaveNet skip 特征 ``[B,Cs,N,T']``。"""
        # 外部统一使用 [B,T,N,C]；卷积内部改为 PyTorch 的 [B,C,N,T]。
        hidden = x.permute(0, 3, 2, 1)
        if hidden.shape[-1] < self.receptive_field:
            hidden = F.pad(hidden, (self.receptive_field - hidden.shape[-1], 0))
        hidden = self.start_conv(hidden)
        # prompt cosine 图可能有负权，正向图和转置反向图分别归一化。
        graph = _row_normalize(
            knowledge_graph, add_self_loops=True, signed=True
        )
        reverse_graph = _row_normalize(
            knowledge_graph.transpose(-1, -2), add_self_loops=True, signed=True
        )
        supports = (graph, reverse_graph) if self.use_reverse_support else (graph,)
        skip: torch.Tensor | None = None
        for filter_conv, gate_conv, skip_conv, graph_conv, norm in zip(
            self.filter_convs,
            self.gate_convs,
            self.skip_convs,
            self.graph_convs,
            self.norms,
        ):
            # 门控时间卷积相当于 filter⊙gate；它会缩短时间轴，残差需右对齐裁剪。
            residual = hidden
            gated = torch.tanh(filter_conv(residual)) * torch.sigmoid(
                gate_conv(residual)
            )
            layer_skip = skip_conv(gated)
            if skip is None:
                skip = layer_skip
            else:
                skip = skip[..., -layer_skip.shape[-1] :] + layer_skip
            hidden = graph_conv(gated, supports)
            hidden = norm(hidden + residual[..., -hidden.shape[-1] :])
        if skip is None:
            raise RuntimeError("Graph WaveNet trunk has no layers")
        return F.relu(skip)


__all__ = [
    "DynamicGraphWaveNetTrunk",
    "SpatioTemporalPatternEncoder",
    "_as_batched_adjacency",
    "prompt_knowledge_graph",
]

