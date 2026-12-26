<div align="center">

# TinyLLM

**从零手写极简大模型分布式训练框架**
从单卡标准训练出发，逐步演进至 **4D 并行** 与 **Qwen4** 端到端训练

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Distributed](https://img.shields.io/badge/Backend-torch.distributed-00599C?logo=nvidia&logoColor=white)](https://pytorch.org/docs/stable/distributed.html)
[![License](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

</div>

工业界分布式训练框架（如 Megatron-LM、DeepSpeed、PyTorch FSDP）往往抽象层次深、组件繁多，难以直观看到通信原语、张量切分、流水调度与显存生命周期的真实代码。**TinyLLM** 旨在用简洁、可读的 PyTorch 代码从零构建核心训练机制，让每一步改动都可验证、可量化。

---

## 目录

- [核心设计理念](#核心设计理念)
- [环境与硬件要求](#环境与硬件要求)
- [快速开始](#快速开始)
- [学习与实现路线图](#学习与实现路线图)
  - [Phase 1：基础组件与单卡基准](#phase-1基础组件与单卡基准)
  - [Phase 2：数据并行与显存切分](#phase-2数据并行与显存切分)
  - [Phase 3：流水并行与混合并行](#phase-3流水并行与混合并行)
  - [Phase 4：4D 并行与 Qwen4 训练](#phase-44d-并行与-qwen4-训练)
- [参考资料与延伸阅读](#参考资料与延伸阅读)

---

## 核心设计理念

- **渐进式演进，单测驱动**：每个阶段聚焦一个核心机制并配套单元测试，按顺序推进即可；项目约 **80%** 为手写核心代码，文档由 AI 辅助生成并持续校对。
- **看清机制，更看重理论算力利用率**：不仅实现 `all_reduce`、`reduce_scatter`、`all_gather` 与 `p2p` 通信原语、显存占用及 Pipeline Bubble，也关注是否逼近硬件理论性能。
- **面向真实模型落地**：从简易基准模型出发，最终打通混合并行抽象并落地到 **Qwen4** 训练验证。

---

## 环境与硬件要求

| 项目 | 要求 | 说明 |
| :--- | :--- | :--- |
| **PyTorch 基础** | 熟悉 `nn.Module` 与训练闭环 | 有 PyTorch 模型训练经验 |
| **Python 版本** | `>= 3.10` | 建议使用独立虚拟环境（如 Conda / `uv`） |
| **深度学习框架** | PyTorch `2.x` | 需启用 CUDA 与 `torch.distributed` |
| **GPU 数量** | **至少 2 张 GPU** | 用于多卡通信、DDP / FSDP / PP 及后续多维并行验证 |

---

## 快速开始

以多卡通信与 `DataParallel` 单元测试为例（单卡基准测试见下方路线图）：

```bash
# 1. 多卡 all_reduce 通信练习
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_reduce_test

# 2. 手写 DataParallel（基于 all_reduce）验证
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_test
```

---

## 学习与实现路线图

### Phase 1：基础组件与单卡基准

打通单卡训练闭环、随机性与日志工具，并验证梯度累积逻辑。

- [x] **基础工具集**
  - `data/random_data.py`：实现 `RandomTrainDataset`
  - `data/demo_model.py`：简易基准模型
  - `utils/seed.py`：随机种子控制
  - `utils/logger.py`：分布式/训练日志
  - `utils/profiling.py`：上下文性能统计
- [x] **标准训练（Standard Training）**
  ```bash
  python3 -m unittest tinyllm.tests.stand_train_test.TestDemoModel
  ```
- [x] **梯度累积（Gradient Accumulation）**
  ```bash
  python3 -m unittest tinyllm.tests.grad_accum_test.TestGradAccumulation
  ```

### Phase 2：数据并行与显存切分

从基础梯度同步走向参数、梯度与优化器状态切分，理解显存与通信之间的权衡。

- [x] **多卡基础工具**
  - `utils/dist.py`：分布式环境初始化
  - `data/random_data.py`：实现 `RandomMultiRankDataset`
- [x] **`all_reduce` 通信练习**（`tests/all_reduce_test.py`）
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_reduce_test
  ```
- [x] **DataParallel**：手动实现数据并行。
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_test
  ```
- [x] **DataParallel**：手动实现基于 `bucket` 的数据并行。
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_bucket_test
  ```
- [x] **`all_gather_into_tensor` 通信练习** （`tests/all_gather_into_tensor_test.py`）
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_gather_into_tensor_test
  ```
- [x] **ZeRO1**：切分优化器状态
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero1_optim_test
  ```
- [x] **`reduce_scatter` 通信练习** （`tests/reduce_scatter_test.py`）
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.reduce_scatter_test
  ```
- [x] **ZeRO2**：切分优化器状态、梯度
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero2_optim_test
  ```
- [x] **ZeRO3**：切分优化器状态、梯度、模型参数
  ```bash
  torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero3_optim_test
  ```
- [ ] **张量并行**
- [ ] **上下文并行**

### Phase 3：流水并行与混合并行

按层切分模型并引入微批次调度，进一步组合跨维度的混合并行。

- [ ] **Pipeline Parallelism（PP）**：按层切分模型到不同 Rank，实现点对点激活值与梯度传递（`send` / `recv`）。
- [ ] **GPipe Schedule**：实现微批次（Micro-batch）流水调度，分析前/反向阶段划分与 Pipeline Bubble 占比。
- [ ] **Pipeline + ZeRO3**：组合流水并行与分片数据并行，处理跨并行维度的通信组划分与梯度同步。

### Phase 4：4D 并行与 Qwen4 训练

补全剩余并行维度，形成完整 4D 并行抽象并在 Qwen4 上完成端到端验证。

- [ ] **4D 并行抽象**：补全 **Tensor Parallelism（TP）** 与 **Context / Sequence Parallelism（CP / SP）** 维度设计。
- [ ] **Qwen4 端到端训练**：接入 **Qwen4** 模型结构，跑通分布式训练与数值一致性、吞吐性能验证。

---

## 参考资料与延伸阅读

| 主题 | 资源 |
| :--- | :--- |
| **算力、显存与通信建模** | [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) |
| **分布式训练动手机制题** | [LLM Training Puzzles](https://github.com/srush/LLM-Training-Puzzles) |
| **极简分布式训练框架参考** | [huggingface/picotron](https://github.com/huggingface/picotron) |
| **大模型分布式训练全景指南** | [The Ultra-Scale Playbook (中文版)](https://huggingface.co/spaces/Gantrol/ultrascale-playbook-zh-cn) |
| **大模型训练排错与工程实践** | [stas00/ml-engineering](https://github.com/stas00/ml-engineering) |