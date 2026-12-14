# TinyLLM 文档总览

本目录按训练机制分篇,每篇对应一个可运行的单测。阅读顺序与仓库 README 的路线图一致:**标准训练 → 梯度累积 → all_reduce → 数据并行 → (后续) 分片与流水线**。

## 各部分简介与显存特征

设模型参数量为 \(\Psi\),fp32 下每参数 4 字节;\(B\) 为 batch size,\(A(B)\) 为激活显存(随 batch 近似线性增长)。

| 文档 | 内容简介 | 单卡显存特征 | 通信 |
|---|---|---|---|
| [utils.md](utils.md) | 种子/日志/性能统计/分布式初始化/数据集/基准模型 | 无训练显存;profiling 提供显存测量手段 | 无 |
| [stand_train.md](stand_train.md) | 单卡标准训练循环,一切对比的基线 | 参数 \(4\Psi\) + 梯度 \(4\Psi\) + 优化器状态 + \(A(B)\) | 无 |
| [grad_accum.md](grad_accum.md) | 梯度累积:小 micro-batch 凑等效大 batch | 参数/梯度/优化器不变,**激活降为 \(A(B/k)\)** | 无 |
| [all_reduce.md](all_reduce.md) | 集合通信原语语义与异步重叠 | 通信 buffer 约等于张量本身大小 | ring 版每 rank 收发 \(2\frac{W-1}{W}N\) |
| [data_parallel.md](data_parallel.md) | 手写 DDP:梯度 hook 同步 + no_sync 累积 | **每 rank 全量副本**,显存零节省,靠冗余换吞吐 | 每 step 一次全量梯度 all_reduce |
| [dp_bucket.md](dp_bucket.md) | 梯度分桶:连续 buffer + 凑齐整桶异步通信,桶大小与重叠权衡 | main_grad 视图避免梯度双份;附 DDP 降显存方案对照表 | 消息数从参数个数降为梯度总量/桶大小 |

后续分片篇(WSDP/FSDP)的显存主线:把上表中"每 rank 全量"的冗余逐项切掉——优化器状态 → 梯度 → 参数,即 ZeRO 三阶段。

## 测试命令索引

```bash
# 单进程
python3 -m unittest tinyllm.tests.stand_train_test.TestDemoModel
python3 -m unittest tinyllm.tests.grad_accum_test.TestGradAccumulation

# 多进程(需 ≥2 GPU,NCCL;本地无 GPU 时自动回落 gloo+CPU)
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_reduce_test
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_test
```

## 正确性判据

所有并行/累积方案的最终参数,必须与单进程标准训练基线 `allclose`(atol 1e-6)。
不用 loss 曲线做验收:噪声大,且无法定位数值偏差来源。