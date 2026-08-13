# TSJT-C5-v2

这是从 TSJT 实验仓库中独立迁移出的 C5-v2 项目。它实现跨城市交通速度预测中的
Horizon-Conditioned Temporal Routing：每个节点、每个预测步独立路由
`30min/1h/3h/6h/12h` 五种物理时间尺度，并由尺度路由权重直接混合五个预测候选。

## 环境

项目需要 Python 3.10、PyTorch 2.1+、NumPy、PyYAML 和 pytest。可以使用：

```bash
conda env create -f environment.yml
conda activate tsjt-c5-v2
```

也可以在已有环境中安装：

```bash
python -m pip install -e '.[dev]'
```

## 数据

数据没有随代码迁移。运行前请准备以下结构：

```text
data/
  chengdu/{dataset.npy,matrix.npy}
  shenzhen/{dataset.npy,matrix.npy}
  metr-la/{dataset.npy,matrix.npy}
  pems-bay/{dataset.npy,matrix.npy}
```

如果原 TSJT 数据目录仍在相邻位置，可以在本项目根目录创建软链接：

```bash
ln -s ../TSJT/data data
```

## 验证

专属测试不读取正式交通数据，也不会启动训练：

```bash
bash scripts/test.sh
```

## 运行

运行单个正式方向：

```bash
export PYTHONPATH="$PWD/src"
python -m tsjt_c5_v2.run --config configs/c5_v2/chengdu_to_shenzhen.yaml
```

依次运行全部四个方向：

```bash
bash c5_v2.sh
```

正式流程包括 source-only Teacher 预训练、source-only retrieval 训练、双城 Stage 3
迁移，以及最终 checkpoint 固化后的一次性 official-test 评估。输出写入 `outputs/`。

## 目录

```text
configs/c5_v2/           四个正式迁移方向配置
docs/tsjt_c5_v2.md       设计与实验协议
src/tsjt_c5_v2/          独立 Python 包
  data/                   数据切分、窗口与指标
  models/                 Encoder、Temporal Bank、Spatial Router、Decoder
  training/               三阶段训练、NPM、TSB 与梯度记忆
  run.py                  可恢复训练和一次性测试状态机
tests/test_c5_v2.py       C5-v2 专属架构与协议测试
c5_v2.sh                 四方向正式运行脚本
```

更完整的模型说明见 [docs/tsjt_c5_v2.md](docs/tsjt_c5_v2.md)，实现身份审计见
[src/tsjt_c5_v2/ARCHITECTURE_AUDIT.md](src/tsjt_c5_v2/ARCHITECTURE_AUDIT.md)。
