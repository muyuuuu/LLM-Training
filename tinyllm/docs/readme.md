# TinyLLM 文档总览

本目录按训练机制分篇，建议按 **标准训练 → 梯度累积 → all_reduce → 数据并行 → 梯度分桶 → ZeRO-1 → reduce_scatter → ZeRO-2 → ZeRO-3** 的顺序阅读。

## 各部分简介与显存特征

设模型参数量为 \(\Psi\),fp32 下每参数 4 字节;\(B\) 为 batch size,\(A(B)\) 为激活显存(随 batch 近似线性增长)。

| 文档 | 内容简介 | 单卡显存特征 | 通信 |
|---|---|---|---|
| [utils.md](utils.md) | 种子/日志/性能统计/分布式初始化/数据集/基准模型 | 无训练显存;profiling 提供显存测量手段 | 无 |
| [stand_train.md](stand_train.md) | 单卡标准训练循环,一切对比的基线 | 参数 \(4\Psi\) + 梯度 \(4\Psi\) + 优化器状态 + \(A(B)\) | 无 |
| [grad_accum.md](grad_accum.md) | 梯度累积:小 micro-batch 凑等效大 batch | 参数/梯度/优化器不变,**激活降为 \(A(B/k)\)** | 无 |
| [all_reduce.md](all_reduce.md) | 集合通信原语语义与异步重叠 | 通信 buffer 约等于张量本身大小 | ring 版每 rank 收发 \(2\frac{W-1}{W}N\) |
| [all_gather_into_tensor.md](all_gather_into_tensor.md) | 分片拼接原语:语义、与 reduce_scatter 的互逆关系、输入输出重叠陷阱 | output 为全量 flat buffer,input 分片需独立存储 | ring 版每 rank 发送 \(\frac{N}{W}\)、接收 \(\frac{W-1}{W}N\) |
| [data_parallel.md](data_parallel.md) | 手写 DDP:梯度 hook 同步 + no_sync 累积 | **每 rank 全量副本**,显存零节省,靠冗余换吞吐 | 每 step 一次全量梯度 all_reduce |
| [dp_bucket.md](dp_bucket.md) | 梯度分桶:连续 buffer + 凑齐整桶异步通信,桶大小与重叠权衡 | main_grad 视图避免梯度双份;附 DDP 降显存方案对照表 | 消息数从参数个数降为梯度总量/桶大小 |
| [reduce_scatter.md](reduce_scatter.md) | reduce/all_reduce/reduce_scatter 三原语对比:规约结果落在谁手里 | 输出仅 \(N/W\) 分片,无全量结果落地 | ring 版每 rank 收发 \(\frac{W-1}{W}N\),为 all_reduce 的一半 |
| [zero2.md](zero2.md) | ZeRO-2 梯度分片:逐段 reduce(dst=owner) 手写 reduce_scatter + no_sync 累积 | 常驻梯度仅 \(4\Psi/W\),无全量梯度 buffer;overlap/no_sync 期间瞬时回升 | 梯度侧约 \(\frac{W-1}{W}\Psi\) + 参数 all_gather,合计约 \(2\frac{W-1}{W}\Psi\) |
| [zero3.md](zero3.md) | ZeRO-3 参数分片原型:整参数所有权 + module hook 按需物化/释放 | 常驻仅 \(\Psi/W\) 参数 + \(\Psi/W\) 梯度,无全量 buffer;计算窗口内临时物化 | 每步前向+反向两次 gather + 梯度 reduce,约 \(3\Psi\) 量级 |

分片训练从 [ZeRO-1 优化器状态分片](zero1.md) 开始。每个 rank 保留全量参数和梯度，只维护本地分片的优化器状态。每步先规约梯度，再用 all-gather 拼回更新后的参数。

[ZeRO-2 梯度分片](zero2.md) 进一步去掉全量梯度 buffer：每个 rank 只常驻自己分片的梯度，hook 内按 shard 边界切段、逐段 `reduce(dst=owner, AVG)`，等价于手写 [reduce_scatter](reduce_scatter.md)。其 `no_sync` 依靠保留 `p.grad` 让 autograd 累积，与 ZeRO-1 的"跳过通信"写法不同。

[ZeRO-3 参数分片原型](zero3.md) 连全量参数 buffer 也去掉：整参数所有权划分，module 级 hook 在计算窗口内按需 all_gather 物化、算完即释放，step 只更新本地分片、不做参数 gather。验收时须先在全 rank 物化再比对（训练后参数是空占位）。

遇到梯度累积时精度对不齐，可查看 [ZeRO-1 异步通信竞态排查记录](zero1.md#五梯度累积精度问题排查)。

## 测试命令索引

```bash
# 单进程
python3 -m unittest tinyllm.tests.stand_train_test.TestDemoModel
python3 -m unittest tinyllm.tests.grad_accum_test.TestGradAccumulation

# 多进程(需 ≥2 GPU,NCCL;本地无 GPU 时自动回落 gloo+CPU)
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_reduce_test
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_gather_into_tensor_test
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_test
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.reduce_scatter_test

# ZeRO-1 使用 ReduceOp.AVG，请使用两张 GPU 和 NCCL
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero1_optim_test
# ZeRO-2 逐段 reduce(dst=owner, AVG)，须 ≥2 进程(单进程不注册梯度 hook)
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero2_optim_test
# ZeRO-3 原型默认 overlap_comm=False(异步路径漏除 W 待修)，验收前须全 rank 物化
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero3_optim_test
```

## 正确性判据

逐参数用 `torch.allclose` 与单进程标准训练基线比较。绝对容差以各测试为准，ZeRO-1 使用 `atol=1e-5`。
不用 loss 曲线做验收:噪声大,且无法定位数值偏差来源。
