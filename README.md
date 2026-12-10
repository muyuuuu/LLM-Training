# TinyLLM

> 从零手写极简大模型分布式训练框架，一步步从标准训练走向 4D 并行与 Qwen4 训练。基础要求：熟悉 pytorch，用 pytorch 训过模型。

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

工业界分布式训练框架（如 Megatron-LM、DeepSpeed、FSDP）往往高度抽象、功能丰富，难以直观看到通信、切分、调度与显存占用的相关代码。**TinyLLM** 的目标是用清晰简洁的 PyTorch 代码从零构建完整的训练框架，掌握分布式训练的核心技术。因此至少需要 2 张显卡。

---

## 核心特性与设计理念

* **渐进式演进**：每一阶段只引入一个核心机制，保证单测验证，按顺序向下学习即可
* **性能分析**：除了关注通信原语（`all_reduce` / `reduce_scatter` / `all_gather` / `p2p`）、显存生命周期与调度气泡（Bubble）。更关注是否达到理论性能
* **面向大模型落地**：最终打通混合并行（Pipeline + FSDP 等 4D 并行思路）并落地到 **Qwen4** 训练

---

## 学习与实现路线图

### Phase 1：基础组件与单卡基准
* [x] **基础工具集**
  * 随机数据集：`data/random_data.py`，实现类 `RandomTrainDataset`
  * 简易基准模型：`data/demo_model.py`
  * 随机种子控制：`utils/seed.py`
  * 分布式/训练日志：`utils/logger.py`
  * 上下文性能统计：`utils/profiling.py`
* [x] **标准训练（Standard Training）**
  ```bash
  python3 -m unittest tinyllm.tests.stand_train.TestDemoModel
  ```
* [x] **梯度累积（Gradient Accumulation）**
  ```bash
  python3 -m unittest tinyllm.tests.grad_accum.TestGradAccumulation
  ```

### Phase 2：数据并行与显存切分

* [x] **基础工具集**
  * 分布式环境初始化：`utils/dist.py`
  * 多 rank 数据集：`data/random_data.py`，实现类 `RandomMultiRankDataset`
  * `all_reduce` 练习：`tests/all_reduce.py`
* [ ] **DataParallel（基于 `all_reduce`）**：手动完成梯度同步、通信与计算对齐及梯度均值化。
* [ ] **Weight-Sharded Data Parallel（ZeRO-2 / 权重与优化器状态切分思路）**：拆分参数/梯度/优化器状态冗余，对比显存与通信量变化。
* [ ] **FSDP（Fully Sharded Data Parallel）**：前向 `all_gather` 聚合权重、反向 `reduce_scatter` 归约梯度，掌握显存换通信的权衡。

### Phase 3：流水并行与混合并行
* [ ] **Pipeline Parallelism（PP）**：按层切分模型到不同 Rank，实现点对点激活值/梯度传递（`send` / `recv`）。
* [ ] **GPipe Schedule**：实现微批次（Micro-batch）流水调度，理解 Forward/Backward 阶段划分与 Pipeline Bubble 占比。
* [ ] **Pipeline + FSDP**：在多卡上组合流水并行与分片数据并行，处理跨并行维度的通信组与梯度同步细节。

### Phase 4：4D 并行与 Qwen4 训练
* [ ] 补全 **Tensor Parallelism（TP）** 与 **Context / Sequence Parallelism（CP / SP）** 维度设计，形成完整的 4D 并行抽象。
* [ ] 接入 **Qwen4** 模型结构，跑通端到端分布式训练与数值/吞吐验证。

---

## 项目结构（规划）

```text
tinyllm/
├── data/
│   ├── random_data.py        # 可复现随机数据集
│   └── demo_model.py         # 便于单测与梯度对齐的简易模型
├── utils/
│   ├── seed.py               # 全局/多卡随机种子管理
│   ├── logger.py             # Rank-aware 日志输出
│   └── profiling.py          # 耗时、显存与吞吐统计上下文
├── parallel/                 # DDP / WSDP / FSDP / PP / TP / 4D 并行实现
├── schedules/                # GPipe 等流水线调度策略
├── models/                   # DemoModel 与 Qwen4 模型实现
└── tests/
    ├── stand_train.py        # TestDemoModel
    └── grad_accum.py         # TestGradAccumulation
```

---

## 快速开始

### 环境要求
* Python `3.10+`
* PyTorch（支持 CUDA 及 `torch.distributed`）
* **至少 2 张 GPU**（用于多卡通信、DDP/FSDP/PP 及后续 4D 并行验证）

### 运行单元测试

```bash
# 1. 标准训练测试
python3 -m unittest tinyllm.tests.stand_train.TestDemoModel

# 2. 梯度累积测试
python3 -m unittest tinyllm.tests.grad_accum.TestGradAccumulation
```

*(多卡分布式脚本后续将通过 `torchrun --nproc_per_node=2 ...` 运行，请在对应阶段测试完成后补充启动命令。)*

---

## 参考资料与延伸阅读

* **算力、显存与通信建模**：[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
* **分布式训练动手机制题**：[LLM Training Puzzles](https://github.com/srush/LLM-Training-Puzzles)
* **极简分布式训练框架参考**：[huggingface/picotron](https://github.com/huggingface/picotron)
* **大模型分布式训练全景指南**：[The Ultra-Scale Playbook (中文版)](https://huggingface.co/spaces/Gantrol/ultrascale-playbook-zh-cn)
* **大模型训练排错与工程实践**：[stas00/ml-engineering](https://github.com/stas00/ml-engineering)
