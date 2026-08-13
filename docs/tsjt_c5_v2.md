# TSJT-C5-v2：Horizon-Conditioned Temporal Routing

## 1. 目标与实验身份

`TSJT-C5-v2` 在 C5-v1 的三阶段跨城市交通预测协议上，引入按预测步分工的
Temporal Bank、逐 horizon Teacher Oracle 和不可绕过的尺度混合 Decoder。核心目标
不是通过额外 entropy/MI 正则迫使路由看起来不均匀，而是让每个节点的每个预测步
能够根据当前交通状态独立选择 `30min/1h/3h/6h/12h` 时间知识，并让该选择直接
决定最终预测。

V2 使用独立的：

- Python 包：`tsjt_c5_v2`；
- 配置目录：`configs/c5_v2/`；
- 协议版本、candidate ID、输出目录和 metrics 文件；
- 根目录运行脚本：`c5_v2.sh`；
- 测试文件：`tests/test_c5_v2.py`。

V2 不读取或覆盖 C5/C5-v1 的 Stage 2/3 checkpoint。由于 Teacher、Temporal Router
和 Decoder 的参数及训练语义均已改变，V2 正式运行不得复用 C4-v4/C5-v1 Stage 1
或 C5 Stage 2 权重。

## 2. C5-v1 Stage 2 回退

V2 的 Stage 2 Spatial 语义恢复为原版 C5，而不是 C5-v1：

| Stage 2 项目 | 原版 C5 | C5-v1 | V2 |
| --- | --- | --- | --- |
| Spatial balance loss | 无 | 加入 Adam 总目标 | 无 |
| Spatial entropy loss | 无 | 加入 Adam 总目标 | 无 |
| Spatial graph loss | 无 | 加入 Adam 总目标 | 无 |
| Spatial Value diversity | 无 | Adam 后独立更新 | 无 |
| NPM 节点加权 | 无 | 无 | 无 |
| Target Gradient Memory | 无 | 无 | 无 |
| MH-TSB | 无 | 无 | 无 |

Stage 2 仍然只访问 source train/validation，仍使用 Adam 训练完整正式模型，Temporal
Bank Value 仍使用独立的小学习率。V2 新增的逐 horizon Temporal Oracle、候选预测和
Router 蒸馏属于 Temporal retrieval 目标，不属于上述被移除的 Spatial 正则。

## 3. 当前问题

C5-v1 将共享 Encoder 输出 `Z:[B,6,N,32]` 在时间轴平均为 `[B,N,32]`，再生成
`alpha:[B,N,5]`。六个预测步共用同一尺度分布，且当前 Stage 2 scale oracle 先把六步
预测误差平均为 `[B,N,5]`。短尺度擅长近端、长尺度擅长远端时，两者会在平均后互相
抵消，Router 最容易收敛到接近均匀的折中解。

V2 必须同时解决：

1. Query 不再丢失六步历史的顺序、趋势和波动；
2. Scale Router 显式包含 horizon 轴；
3. Teacher Oracle 保留逐 horizon 尺度误差；
4. 只有 Teacher 尺度差异可信时才监督 Router；
5. 最终预测由尺度候选经过 `alpha` 混合，使 Decoder 无法绕过 Router。

## 4. 正式张量语义

固定维度：

```text
B: batch
T: 6 个输入步
N: 城市节点数
H: 6 个预测步
S: 5 个物理尺度
K: 32 个 prototype/scale
M: 8 个 token/prototype
D: 32 维正式 prompt
Dt: 128 维 Temporal Value
Dr: 64 维 horizon router
```

关键张量：

```text
encoded                 [B,T,N,D]
prototype route beta    [B,N,S,K]
scale prompts           [B,T,N,S,D]
horizon query           [B,N,H,Dr]
horizon scale alpha     [B,N,H,S]
horizon time attention  [B,N,H,T]
horizon-scale context   [B,N,H,S,D]
scale candidates        [B,N,H,S,1]
prediction              [B,H,N,1]
```

`beta` 保持 horizon-independent：它回答“当前节点在每个尺度内属于哪种交通模式”。
`alpha` 改为 horizon-dependent：它回答“当前预测步应如何使用五种物理尺度”。

## 5. Horizon Query

### 5.1 完整历史分支

每个节点的六步 Encoder 输出展平为：

\[
z^{flat}_{b,n}=\operatorname{Flatten}(Z_{b,:,n,:})\in\mathbb R^{192}.
\]

从归一化速度构造不读取未来的显式统计量：

\[
r_{b,n}=[v_{last},\Delta v_{last},\overline{\Delta v},
\operatorname{slope}(v),\operatorname{std}(v),\operatorname{range}(v),
\Delta^2v_{last}].
\]

通过 MLP 得到完整历史残差 Query：

\[
q^{flat}_{b,n}=MLP([z^{flat}_{b,n},r_{b,n}]).
\]

### 5.2 Horizon cross-attention 分支

六个预测步各有可学习 Horizon Query。它们以六步 Encoder 输出为 Key/Value：

\[
q^{attn}_{b,n,h}=MHA(e_h,Z_{b,:,n,:},Z_{b,:,n,:}).
\]

近端和远端预测因此可以关注不同历史位置。

### 5.3 物理预测距离

Horizon 表示同时包含离散步号和实际分钟数。METR-LA/PEMS-BAY 的六步是
`5,10,...,30min`，成都/深圳是 `10,20,...,60min`：

\[
e_h^{lead}=MLP(\log(1+lead\_minutes_h)).
\]

最终 Query：

\[
q_{b,n,h}=LayerNorm(q^{attn}_{b,n,h}+q^{flat}_{b,n}+e_h^{lead}).
\]

## 6. Horizon Scale Router

每个尺度 Key 由可学习身份、物理时长和冻结/可训练 Bank 内容共同组成：

\[
k_s=k_s^{learned}+W_d\log(1+d_s)+W_bPool(Bank_s),
\]

其中 `d_s={30,60,180,360,720}` 分钟。路由为：

\[
l_{b,n,h,s}=\frac{\langle norm(q_{b,n,h}),norm(k_s)\rangle}{\tau},
\qquad
\alpha_{b,n,h,s}=softmax_s(l_{b,n,h,s}).
\]

温度使用 `[0.1,1.0]` 内的有界可学习标量，并初始化为 `0.5`，避免训练初期过早
one-hot。物理时长只作为先验，不硬编码“h1 必须短尺度、h6 必须长尺度”。

## 7. Horizon-specific Temporal Context

保留 C5-v1 的每尺度 prototype retrieval 和 cross-attention，得到：

\[
P\in\mathbb R^{B\times T\times N\times S\times D}.
\]

Horizon Query 对六步输入产生共享于五尺度的时间注意力：

\[
a_{b,n,h,t}=softmax_t(q_{b,n,h}^{T}W_zZ_{b,t,n}).
\]

每个 horizon/scale 的 context 为：

\[
C_{b,n,h,s}=\sum_ta_{b,n,h,t}P_{b,t,n,s}.
\]

实现允许概念上存在 `[B,N,H,S,D]`，但 source batch 大、节点多时应按尺度计算或用
einsum，避免长期物化不必要的中间张量。

供 Graph WaveNet 使用的输入步 Prompt 由 horizon 平均权重生成：

\[
\bar\alpha_{b,n,s}=\frac1H\sum_h\alpha_{b,n,h,s},\qquad
P^{trunk}_{b,t,n}=\sum_s\bar\alpha_{b,n,s}P_{b,t,n,s}.
\]

## 8. 不可绕过的 Scale Mixture Decoder

Graph WaveNet 产生节点特征 `F:[B,N,C]`。对每个 horizon/scale，使用共享 Decoder：

\[
u_{b,n,h,s}=LayerNorm(W_fF_{b,n}+W_cC_{b,n,h,s}+W_he_h+W_sk_s),
\]

\[
r_{b,n,h,s}=D_{shared}(u_{b,n,h,s}),\qquad
\hat y^{scale}_{b,n,h,s}=x_{last}+r_{b,n,h,s}.
\]

最终 Temporal 预测必须直接混合五个尺度候选：

\[
\hat y^{temporal}_{b,n,h}=\sum_s\alpha_{b,n,h,s}\hat y^{scale}_{b,n,h,s}.
\]

所有尺度共享投影和 MLP，只用 context、horizon embedding 和 scale embedding 区分，
防止两天目标数据下五套独立 head 过拟合。现有 bounded Spatial CPRR 作为小幅残差：

\[
\hat y=\hat y^{temporal}+\delta^{spatial},\qquad |\delta^{spatial}|\le0.5.
\]

因为 `alpha` 直接参与最终混合，Decoder 无法像辅助路由那样绕过 Temporal Bank。

## 9. Prompt 稳定化

Spatial Prompt 和 Temporal Prompt 在融合前分别 RMSNorm：

\[
p_s=RMSNorm(p_s^{raw}),\qquad p_t=RMSNorm(p_t^{raw}).
\]

使用有界门控：

\[
p_{joint}=g_sp_s+g_tp_t,\qquad g_s=\sigma(\theta_s),\quad g_t=\sigma(\theta_t).
\]

初始化 `g_s≈0.7, g_t≈0.3`。这避免已有实验中 Spatial Prompt RMS 达到数十倍后吞没
Temporal 分支。知识图仍由稳定化后的 Spatial Prompt 构造。

## 10. Teacher 改造

### 10.1 共享与专用表示

Teacher 每尺度表示拆成：

\[
T_s=T_s^{shared}+T_s^{specific}.
\]

只对 shared 部分做弱跨尺度对齐；specific 部分保存尺度差异。原 C5-v1 直接让完整
pooled 表示互相相似的约束被移除，避免五尺度同质化。

### 10.2 共享 Horizon Decoder

五个尺度必须共享 Pooler 和 Horizon Decoder：

\[
\hat y^T_{b,n,h,s}=D_T(T_{b,n,s},e_h,k_s).
\]

不能为每个尺度使用独立 head，否则尺度误差会混入 head 训练质量差异。

### 10.3 逐 horizon Oracle

Teacher 误差保留全部 horizon：

\[
e^T_{b,n,h,s}=|\hat y^T_{b,n,h,s}-y_{b,n,h}|,
\]

\[
\pi^T_{b,n,h,s}=softmax_s(-e^T_{b,n,h,s}/\tau_o).
\]

不再像 C5-v1 那样对六步误差取平均。

### 10.4 置信监督

定义最优与次优尺度相对间隔：

\[
g_{b,n,h}=\frac{e^T_{(2)}-e^T_{(1)}}{|e^T_{(2)}|+\epsilon}.
\]

仅在 `g>delta` 且 Oracle normalized entropy 不超过上限时监督 Router。无置信样本仍
参与 forecast、prototype 和 candidate loss，但不参与 scale KL，避免近似均匀的
Teacher 目标把 Student 拉回均匀路由。

## 11. Stage 1 目标

\[
L_{S1}=L_{future}+\lambda_{shared}L_{align}
+\lambda_{specific}L_{decorrelation}.
\]

`L_future` 对五尺度、六 horizon 等权训练同一个共享 Teacher Decoder。
Prototype medoid 继续从真实 token sequence 中选择，保持 `[5,32,8,128]` Value 身份。

## 12. Stage 2 目标

Stage 2 只访问 source train/validation：

\[
L_{S2}=L_{forecast}+\lambda_\beta L_{prototype}
+\lambda_\alpha L_{route}+\lambda_cL_{candidate}
+\lambda_aL_{anchor}+\lambda_dL_{prototype-div}.
\]

其中：

\[
L_{prototype}=KL(\beta^T\Vert\beta^S),
\]

\[
L_{route}=\frac{\sum m\,KL(\pi^T\Vert\alpha)}{\sum m+\epsilon},
\]

候选尺度同时接受共享 Teacher 蒸馏和置信 Oracle 加权的真实目标监督：

\[
L_{candidate}=SmoothL1(\hat y^{scale},\hat y^T)
+\frac{\sum m\sum_s\pi^T_s|\hat y^{scale}_s-y|}
{\sum m+\epsilon}.
\]

第一项让五个候选继承各物理历史尺度的 Teacher 语义，第二项让可信的优势尺度直接
贴近真实目标；这比把五个候选全部等权回归同一目标更不容易同质化。

Stage 2 不加入 Spatial balance/entropy/graph，不执行 Spatial Value diversity，不使用
NPM、Target Gradient Memory 或 MH-TSB。Temporal Bank Value 在 Stage 2 使用独立小
学习率细化，在选中 Stage 2 checkpoint 后冻结。

## 13. Stage 3 与 MH-TSB

Stage 3 保留 C5-v1 的 NPM、aggregate Target Gradient Memory、Target-Safe scaling、
六 Horizon Gradient Memory、精确 active-set MH-TSB 和独立 Spatial Value diversity。

每个 horizon 的目标为：

\[
L_T^h=MAE_T^h+R_{spatial,T}.
\]

正式 V2 第一版不在 target 上运行长历史 Teacher，避免扩大正式目标数据协议；Horizon
Router 通过逐 horizon forecast 梯度继续适配。aggregate 仍满足：

\[
L_T=\frac1H\sum_hL_T^h,
\]

因此现有 MH-TSB 可以保护 Horizon Query、Scale Router、Mixture Decoder 和共享主干。
Temporal Value 继续不进入 Stage 3 trainable tuple，并逐 epoch 做 bitwise 审计。

## 14. 正式初始配置

```yaml
model:
  kwargs:
    horizon_router_dim: 64
    horizon_router_heads: 4
    horizon_router_temperature_initial: 0.5
    horizon_router_temperature_min: 0.1
    horizon_router_temperature_max: 1.0
    prompt_spatial_gate_initial: 0.7
    prompt_temporal_gate_initial: 0.3
pretraining:
  scale_temperature: 0.1
  scale_oracle_min_relative_gap: 0.02
  scale_oracle_max_normalized_entropy: 0.9
  loss_weights:
    teacher_shared_alignment: 0.1
    teacher_specific_decorrelation: 0.05
    forecast: 1.0
    bank: 0.1
    retrieval: 1.0
    scale: 0.1
    prototype_anchor: 0.01
    diversity: 0.01
```

超参数必须通过 source validation 或严格的 target 内部开发切分选择，不得访问 official
test。正式协议锁定后使用目标完整前两天重新训练。

## 15. 诊断与验收

每个 Stage 2/3 epoch 至少记录：

- `alpha` 的正式形状身份 `[B,N,H,S]`；
- 每个 horizon 的 scale load、entropy、max probability；
- Teacher Oracle 的 relative gap、normalized entropy、confidence coverage；
- Student/Teacher 每 horizon top-1 agreement；
- 每个 horizon/scale candidate MAE；
- Horizon Query 时间注意力；
- 正常、uniform-alpha 和 horizon-shuffled-alpha 的反事实预测差异；
- Temporal/Spatial Prompt RMS 和融合门控；
- 原 C5-v1 的 MH-TSB、Target-Safe、memory 和 Temporal Value freeze 审计。

进入正式四方向实验前，至少满足：

1. Oracle confidence coverage 不低于 20%；
2. Student/Teacher scale top-1 agreement 明显高于随机 20%；
3. 六个 horizon 的 Scale Load 不完全相同；
4. uniform-alpha 或 horizon-shuffle 会造成可测的预测变化；
5. Temporal Router 和 Context 获得有限且非零梯度；
6. Stage 2 无任何 Spatial route/diversity loss 或独立 Spatial Value 更新；
7. Stage 3 aggregate/horizon 目标恒等式、MH-TSB feasibility 和 Target-Safe 成立；
8. Temporal Bank Value 在 Stage 3 gradient 为 `None` 且 bitwise 不变；
9. official test 仍只在 final checkpoint 固化后访问一次。

## 16. 必需消融

```text
A  C5-v1 baseline
B  shared Teacher Decoder + per-horizon Oracle
C  B + horizon-conditioned Scale Router
D  C + Scale Mixture Decoder
E  D + full-history/statistics Query
F  E + confidence-masked distillation
G  F + prompt RMSNorm/bounded gates
```

关键反事实：把 `alpha` 强制设为均匀、打乱 horizon 轴、逐个屏蔽物理尺度。如果正常
Router 与这些反事实几乎没有差异，则不得把路由熵变化解释为有效时间尺度分工。
