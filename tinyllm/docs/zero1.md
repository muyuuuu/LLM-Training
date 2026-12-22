# ZeRO-1 优化器状态分片

[优化器实现](../zero/zero1_optim.py) · [等价性测试](../tests/zero1_optim_test.py) · [异步梯度累积精度问题复盘](#五梯度累积精度问题排查)

## 一、每个 rank 负责更新哪部分参数？

[数据并行](data_parallel.md)中，每个 rank 都用相同的平均梯度更新全部参数，也保存了相同的优化器状态。ZeRO-1 把更新工作分给各个 rank。每个 rank 只保存自己负责的那部分动量或 Adam 一、二阶矩，更新后再把参数拼回完整模型。

假设模型有 7 个可训练标量，数据并行组有 2 个 rank。为了让每个 rank 发送等长的分片，末尾补一个零。

```text
两个 rank 都持有
_zero_param    [ p0 p1 p2 p3 | p4 p5 p6  0 ]
_zero_grad     [ g0 g1 g2 g3 | g4 g5 g6  0 ]
                 └─ rank 0 ─┘  └─ rank 1 ─┘
                       ↓              ↓
本地优化器更新     p0' p1' p2' p3'   p4' p5' p6' 0
                       └── all_gather ──┘
两个 rank 得到  [ p0' p1' p2' p3' | p4' p5' p6' 0 ]
```

分片按扁平数组的元素下标切，边界可以落在一个权重矩阵中间。设参数元素数为 P，组大小为 W，每片长度 S = ceil(P / W)，rank r 负责半开区间 `[r*S, (r+1)*S)`。

## 二、从模型构造到一次更新

| 阶段 | 代码中的操作 | 为什么这样做 |
|---|---|---|
| 初始化 | `_broadcast_params()` 从全局 rank 0 广播模型参数 | 所有副本从同一组权重开始。当前测试使用 WORLD 组 |
| 展平 | 将可训练参数复制到 `_zero_param`，再让 `p.data` 指向对应视图 | 后续写回全量参数时，模型直接看到新值 |
| 分片 | `_shard` 是本地参数片的独立副本，`_shard_grad` 是 `_zero_grad` 的切片视图 | 内部优化器只接收一个本地参数，梯度无需再复制 |
| 反向传播 | 每个参数的 post-accumulate hook 执行 `dst_slice.add_(grad_flat)` 并清空 `p.grad` | 跨 micro-batch 的累积值保存在扁平梯度中 |
| 梯度同步 | 最后一次 backward 对每个参数切片执行 `all_reduce(AVG)` | 得到各 rank 的平均梯度。异步模式下保存 Work 句柄 |
| 更新与回写 | `step()` 等待通信，将 `_shard_grad` 赋给 `_shard.grad`，执行本地更新，再 `all_gather_into_tensor` | 下一次 forward 需要所有 rank 的最新参数 |

**显存怎么算？** 忽略 padding，按 FP32 计算。每个 rank 常驻全量参数和梯度约 8P 字节，另有 `_shard.clone()` 对应的本地参数副本约 4P/W 字节。SGD 动量约 4P/W 字节，AdamW 两个矩约 8P/W 字节。参数视图和梯度视图不重复计费。这里未计激活、临时张量和通信工作区。以带动量的 SGD、W=2 为例，本实现约为 12P 字节，与普通数据并行持平，因为额外的参数副本抵消了动量分片节省的空间。

**通信怎么算？** 每步对每个参与训练的参数做一次梯度 all-reduce，再对更新后的参数做一次 all-gather。这里保留了全量梯度，没有使用 reduce-scatter，也没有像[梯度分桶](dp_bucket.md)那样合并小消息。

## 三、训练循环与梯度累积

下面是一个 epoch 的写法。假设各 rank 的 micro-batch 等大，损失函数取样本均值，累积步数为 K。

```python
from contextlib import nullcontext

zero_optim.zero_grad()
for batch_idx, (data, target) in enumerate(data_loader):
    data, target = data.to(device), target.to(device)
    need_sync = (batch_idx + 1) % accum_steps == 0
    with nullcontext() if need_sync else zero_optim.no_sync():
        loss = loss_fn(model(data), target) / accum_steps
        loss.backward()

    if need_sync:
        zero_optim.step()
        zero_optim.zero_grad()
```

- 前 K−1 次用 `no_sync()` 暂时关闭 hook 中的通信，本地梯度照常累加。退出上下文会恢复原来的开关。
- 第 K 次正常反传，每个参数的 hook 对已累积的梯度求跨 rank 均值。损失已除以 K，通信再除以 W，得到 W×K 个等大 micro-batch 的平均梯度。
- `overlap_comm` 控制发起通信后是否异步返回。它与 `no_sync()` 分别控制“是否异步”和“本次是否通信”。K=1 时每次都同步梯度，仍可开启异步通信。
- 当前实现依赖最后一次反传触发所有需要同步的参数 hook，且各 rank 的集合通信顺序一致。若模型有动态分支，前几次用到、最后一次未用到的参数需要另外处理。

## 四、如何验证与单进程等价

在仓库根目录使用两张 GPU 和 NCCL 运行。

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero1_optim_test
```

测试在 rank 0 构造优化器之前用 `deepcopy(model)` 保存基线。两条路径都使用 SGD，学习率 0.01，动量 0.9，训练 3 个 epoch。[数据集](../data/random_data.py)用独立的随机数生成器生成同一串样本，再按下标对 rank 数取模分配。

| 用例 | 每个 rank 的 micro-batch | 累积次数 | 每次更新的全局样本数 |
|---|---:|---:|---:|
| `test_zero1_no_accum` | 32 | 1 | 64 |
| `test_zero1_acc` | 16 | 2 | 64 |

每个 epoch 有 1000 个样本，基线用 `drop_last=True` 完成 15 次更新，共 960 个样本。K=2 时每个 rank 有 31 个完整 micro-batch，最后一个只累积、不更新，下个 epoch 开始时清零。因此两条路径都更新 45 次。日志中的最后一个 loss 可能来自未参与更新的 micro-batch，还除过 K。验收以 rank 0 逐参数执行的 `torch.allclose(param, ref_param, atol=1e-5)` 为准。

**运行限制**　本机 CPU/Gloo 环境会在 `ReduceOp.AVG` 处报错。当前实现也要求多进程，单进程会跳过梯度 hook 和参数回写。单进程基线请使用测试里的普通 SGD。

## 五、梯度累积精度问题排查

**结论**　旧实现每次 backward 都对同一块梯度内存发起原地异步 all-reduce，却等到 `step()` 才调用 `wait()`。累积两次时，第二次本地写入可能与第一次规约重叠。当前训练循环只在累积组的最后一次 backward 发起通信。

### 从广播和随机种子查起

最初的现象是加入初始化广播、移除每次建模前的 `set_seed()` 后，参数等价性测试出现偏差。关闭广播曾让测试通过，改用 `async_op=False` 也能恢复精度。为了区分初始值差异和训练过程中的偏差，按以下顺序做对照。

1. **检查起点。** rank 0 在广播前复制 `ref_model`，广播以 rank 0 为源。比较广播后的完整参数，再比较每个 rank 的 `_shard` 与对应区间。固定初始权重的双进程实验中，两项都逐元素一致。
2. **检查随机性。** 每次建模前重置 seed 会让不同用例从相同权重出发。等价性测试只要求同一次比较的起点一致。模型靠复制和广播对齐，数据集在每次迭代时单独初始化 `torch.Generator`。无需通过反复重置全局 seed 来维持等价性。
3. **固定起点，分别切换广播、累积次数和异步通信。** 观察哪些组合会让最终参数偏离基线。

下表是旧训练循环的一次本地双进程 CPU/Gloo 对照，数值为训练结束后相对基线的最大参数绝对误差。由于本机 Gloo 不支持 AVG，实验在内存中将平均改为先除以 2 再做 SUM。项目代码仍使用 AVG。

| 累积次数 | 规约方式 | 关闭广播 | 开启广播 |
|---:|---|---:|---:|
| 1 | 异步 | 2.98e-08 | 2.98e-08 |
| 2 | 异步 | 3.08e-02 | 5.22e-02 |
| 2 | 同步 | 2.98e-08 | 2.98e-08 |

关闭广播后仍能复现偏差，说明广播并非触发问题的必要条件。广播可能影响执行时序，但这组实验没有测量 NCCL 时间线，无法证明广播如何影响某一次运行。竞态的误差大小也不固定。

### 为什么一次安全，两次就可能出错？

只跟踪一个参数对应的 `dst_slice`。旧逻辑在每次 backward 中执行以下操作。

```python
dst_slice.add_(grad_flat)
work = dist.all_reduce(dst_slice, op=dist.ReduceOp.AVG,
                       group=self._group, async_op=True)
self._works.append(work)
```

`all_reduce` 会把结果写回输入。保存 Work 句柄不会复制输入，也不会阻止后续写入。

```text
K=1
  add_(g1) → 发起规约 → step 等待规约 → 更新 → 清零 → 下一次 add_

K=2，旧逻辑的一种可能时序
  计算流    add_(g1) → 计算第二批梯度 → add_(g2) → 发起第二次规约 → step 等待
               ↓                         ↑
  通信流       └──── 第一次规约读取并写回同一切片 ────┘
```

若第一次规约已经读走输入，在第二次加法之后才写回结果，第二批梯度就可能被覆盖。此时即使最后等到两次通信都完成，也无法恢复已丢失的值。

**连续两次加法为什么可以？** 在本例的默认 CUDA 计算流上，两次 `add_` 按提交顺序执行。CPU 提交第二次操作时，第一次可以还没执行完。真正缺失的依赖是 NCCL 通信流写回切片之后，计算流才能再次改写它。对 CUDA 通信调用 `work.wait()` 可让调用方当前流上的后续操作等待通信，无需整张卡同步。

**为什么同步模式能对齐？** 假设两个 rank 第一批的梯度贡献分别是 2、4，第二批是 6、8，数值已包含损失缩放。同步模式先平均得到 3，再分别加到 9、11，最后平均得到 10。先本地累积得到 8、12，再平均也得到 10。前者多做了一轮规约。

### 修复与回归检查

[训练循环](#三训练循环与梯度累积)用 `zero_optim.no_sync()` 包住前 K−1 次前向和反向。hook 在累加并清空 `p.grad` 后才检查开关，因此跳过通信时不会丢失本地梯度。最后一次 backward 正常发起异步规约，`step()` 等待完成后更新分片。这样保留了不同参数之间的计算通信重叠。

在两张 GPU 上分别执行两个用例，再运行整个测试类，确认连续运行时也能通过。

```bash
test_class=tinyllm.tests.zero1_optim_test.TestZero1Optim
torchrun --nproc_per_node=2 -m unittest "${test_class}.test_zero1_no_accum"
torchrun --nproc_per_node=2 -m unittest "${test_class}.test_zero1_acc"
torchrun --nproc_per_node=2 -m unittest "$test_class"
```

- **检查精度。** 两个用例都应通过最终参数比较。若只有 K=1 也能复现误差，先检查初始分片、首步平均梯度和 all-gather 后的参数。这种情况下没有第二次累积写入，本文的竞态解释不适用。
- **检查通信次数。** 当前 DemoModel 有 4 个独立参数张量，每个 epoch 更新 15 次。用模拟通信句柄检查训练循环时，K=1 和 K=2 每个 rank 都应发起 60 次梯度规约，结束时没有未等待的句柄。此次本地检查符合预期。
- **区分验证范围。** 模拟句柄只检查调用次数与等待顺序。上表是修复前的对照实验，修复后的完整 NCCL 精度测试仍需在 GPU 环境验证。
