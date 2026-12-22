# ZeRO-3 参数分片与按需物化（教学原型）

[优化器实现](../zero/zero3_optim.py) · [等价性测试](../tests/zero3_optim_test.py) · [前置：ZeRO-2](zero2.md)

## 一、从 ZeRO-2 到 ZeRO-3：参数也分片

[ZeRO-2](zero2.md) 去掉了全量梯度 buffer，但每个 rank 仍常驻全量参数（`_zero_param`）。ZeRO-3 把参数也分片：**平时每个 rank 只保留自己拥有的参数分片 `_shard` 与梯度分片 `_shard_grad`（各约 \(\Psi/W\)），不常驻任何全量 buffer**。前向/反向需要完整权重时，由 hook 临时 gather 物化，算完立即释放。

与 ZeRO-2 的等长扁平分片不同，本原型按**整参数**划分所有权：`owner = min(offset * W // numel, W - 1)`，一个参数完整属于一个 rank，各 rank 分片不等长。原因：物化是**逐参数** all_gather，要求每个 rank 交出的输入等长（都等于该参数的 numel）；若按等长 flat 分片把参数切碎，就无法按参数独立 gather。

```text
平时（常驻）                          计算窗口内（临时）
rank 0: _shard [p0 p1]                module 要算了 → all_gather 物化 p0
rank 1: _shard [p2 p3]                p.data 挂上完整权重 → 计算
        _shard_grad 各 Ψ/W            算完 → p.data 置空占位，释放
```

## 二、生命周期：从构造到一次更新

| 阶段 | 代码中的操作 | 为什么这样做 |
|---|---|---|
| 初始化 | `_broadcast_params()` 从 rank 0 广播完整参数 | 分片前所有副本起点一致 |
| 所有权划分 | 按参数顺序累加 offset，整参数分给 W 个 rank，记录 `_owner`/`_shard_numels`/`_shard_starts` | 参数边界 = 分片边界，逐参数通信不跨 rank |
| 分片与释放 | owner 把权重拷进 `_shard_flat`；所有 `p.data = torch.empty(0)` | 原始全量存储失去引用即释放，平时只留 Ψ/W |
| 按需物化 | module 级 forward/backward hook `_acquire`：引用 0→1 时 `_materialize_param`（list 版 `all_gather`，取 owner 槽 view 回原 shape） | 前向拦截点只在 module 上；只有 owner 槽是真数据，其余是等长占位 |
| 即时释放 | forward/backward 结束 hook `_release`：引用归零时 `p.data` 置空 | 任一时刻只物化"正在计算的模块"的参数，峰值远小于 Ψ |
| 梯度规约 | 参数级 post-accumulate hook：`reduce(grad, dst=owner, SUM)`，owner 以 `alpha=1/W` 累进 `_shard_grad` | 整参数所有权下无需切段，逐参数定向规约 |
| 更新 | `step()` 排空异步句柄 → `_shard.grad = _shard_grad` → 本地 `optim.step()` | **不做参数 gather**：下次物化直接从更新后的 `_shard` 读，权重自然传播 |

**显存怎么算？** 忽略临时量，按 FP32。常驻：参数分片 4P/W + 梯度分片 4P/W + 优化器状态（SGD 动量 4P/W，AdamW 8P/W）。带动量 SGD、W=2 时约 **6P 字节**，低于 ZeRO-2 的 10P 与 DDP 的 12P。瞬时峰值 ≈ 常驻 + 当前模块物化量（list all_gather 期间 W×m，保留 m）；模块越小峰值越贴近常驻。`no_sync` 累积期间全量梯度驻留 `p.grad`，与 ZeRO-2 同样是预期 trade-off。

**通信怎么算？** 每步每个参数要 gather 两次（前向 + 反向各一次）再 reduce 一次梯度，总量约 **3Ψ 量级**，高于 ZeRO-2 的约 2Ψ——这是参数分片换显存的通信代价。且整参数所有权下非 owner 槽是垃圾占位，list all_gather 仍会搬运它们；语义最贴切的其实是 `broadcast(src=owner)`（输出只需 n，无垃圾槽）。本原型未分桶，消息数 = 参数数 × 3。

## 三、no_sync 与梯度累积

与 ZeRO-2 同款：hook 在清空 `p.grad` **之前**检查 `_require_grad_sync`，no_sync 期间提前 return 保留梯度，让 autograd 跨 micro-batch 累加；最后一次 backward 对累积总和做定向规约（规约线性，先求和再除 W 等价）。损失仍须除以 K。

注意 no_sync 只跳过**梯度 reduce**，物化/释放的 all_gather 照常发生——前向/反向只要计算就需要完整权重，这部分通信省不掉。

## 四、如何验证与单进程等价

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero3_optim_test
```

测试结构与 [zero2_optim_test.py](../tests/zero2_optim_test.py) 一致：rank 0 在构造优化器**之前** `deepcopy(model)`（构造后 `p.data` 已是空占位），SGD(lr=0.01, momentum=0.9)，3 epoch × 1000 样本。

| 用例 | 每个 rank 的 micro-batch（W=2） | 累积次数 K | 每次更新的全局样本数 |
|---|---:|---:|---:|
| `test_zero3_no_accum` | 32 | 1 | 64 |
| `test_zero3_acc` | 16 | 2 | 64 |

数据对齐与尾部丢弃的推导同 [zero2.md 第四节](zero2.md#四如何验证与单进程等价)：交错切分下每 epoch 双方均 15 步、消费同样 960 样本，尾部不足一组的累积梯度被下个 epoch 的 `zero_grad()` 丢弃，恰对齐基线 `drop_last`。

**ZeRO-3 特有的验收步骤**：训练结束后参数处于空占位状态，直接比对会失败。测试在**所有 rank** 上按相同顺序调用 `_materialize_param` 物化全部参数（内含 all_gather 集合通信，不能只放在 rank 0 分支），再由 rank 0 逐参数 `allclose(atol=1e-5)`。

**overlap_comm 默认 False**：当前实现的异步路径 `_sync_grads` 累加时漏了 `alpha=1/W`（同步路径有），`overlap_comm=True` 会把梯度放大 W 倍。测试避开该路径；修复前不要开启。

## 五、易错点与运行限制

1. **空占位不是 bug**：训练循环外读 `p.data` 得到 numel=0 是设计使然；任何"训练后检查/保存权重"的逻辑都必须先物化（且全 rank 同序，集合通信）
2. **异步路径漏除 W**（当前已知问题）：`_sync_grads` 的 `add_(grad_flat)` 应为 `add_(grad_flat, alpha=1.0/W)`，与同步路径一致；修复前 `overlap_comm=True` 数值错误
3. **整参数所有权是逐参数 gather 的前提**：各 rank 输入必须等长 n；等长 flat 分片会切碎参数，不能直接套用本物化路径
4. **list vs flat all_gather**：只有 owner 槽有效。flat 版需 `narrow(owner*n, n)` 且必须 clone（否则 view 拖住整块 W×n storage）；list 版取 `gathered[owner]` 后其余自然释放，本原型选 list 版
5. **引用计数与共享模块**：`modules()` 按对象去重，DemoModel 共享的 Linear 只注册一组 hook，多次调用靠 `_active_refs` 平衡；`recurse=False` 防止父子模块重复覆盖同一参数
6. **集合通信顺序一致**：物化 gather 与梯度 reduce 都是集合操作，所有 rank 的模块执行顺序必须一致，否则死锁；进程组每测试类只建一次
7. **step 后没有 gather 不是漏了同步**：权重更新通过"下次物化读 `_shard`"传播，这是 ZeRO-3 与 ZeRO-1/2（step 末尾拼回全量 buffer）的关键区别
8. **后端与进程数**：建议 `torchrun --nproc_per_node>=2` 验证（单进程路径虽有 W==1 分支，未经测试证实）；gloo/NCCL 注意事项同其余测试