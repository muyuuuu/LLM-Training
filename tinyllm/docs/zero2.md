# ZeRO-2 梯度分片

[优化器实现](../zero/zero2_optim.py) · [等价性测试](../tests/zero2_optim_test.py) · [前置：reduce_scatter 原语](reduce_scatter.md)

## 一、从 ZeRO-1 到 ZeRO-2：梯度也分片

[ZeRO-1](zero1.md) 只分片优化器状态，每个 rank 仍常驻全量梯度 buffer，并对全量梯度做 all_reduce——每个 rank 都拿到了完整的平均梯度，却只用其中自己负责的那一片，其余部分的显存和通信都浪费了。

ZeRO-2 的核心：**每个 rank 只常驻自己负责分片的梯度（\(\Psi/W\)），规约结果也只落到拥有者手里**。全量梯度 buffer 不再分配，all_reduce 换成"规约后切分"的 reduce_scatter 语义。

本实现沿用 ZeRO-1 的等长扁平分片：设可训练元素总数为 P，组大小为 W，每片长度 S = ceil(P / W)，rank r 拥有全局扁平区间 `[r*S, (r+1)*S)`。**边界可以落在一个权重矩阵中间**，因此 hook 内要把单个参数的梯度按 shard 边界切段处理。

```text
两个 rank 都持有参数 buffer
_zero_param    [ p0 p1 p2 p3 | p4 p5 p6  0 ]   ← p.data 是其视图
                 └─ rank 0 ─┘  └─ rank 1 ─┘
梯度只留本地分片
rank 0: _shard_grad [ g0 g1 g2 g3 ]   rank 1: _shard_grad [ g4 g5 g6 0 ]
              ↓ 本地优化器更新                ↓
        _shard [ p0'..p3' ]            _shard [ p4'..p6' 0 ]
              └──── all_gather_into_tensor ────┘
_zero_param    [ p0' p1' p2' p3' | p4' p5' p6' 0 ]
```

## 二、从模型构造到一次更新

| 阶段 | 代码中的操作 | 为什么这样做 |
|---|---|---|
| 初始化 | `_broadcast_parameters()` 从 rank 0 广播参数 | 所有副本从同一组权重开始 |
| 展平 | 参数复制进 `_zero_param`，`p.data` 重指向对应视图 | step 后写回全量 buffer 时模型直接看到新值 |
| 分片 | `_shard` 用 `narrow().clone()` 独立存储；`_shard_grad` 是 S 长度的独立 buffer | clone 避免 all_gather 输入输出内存重叠；梯度不再分配全量 buffer |
| 反向传播 | post-accumulate hook 把 `p.grad` 展平、清空，按 `owner = cur // S` 切段 | 每段梯度只发给拥有该区间的 rank |
| 梯度规约 | 每段 `dist.reduce(seg, dst=owner, op=AVG)`；owner 累进 `_shard_grad`，非 owner 通完即弃 | 逐段 reduce(dst) 组合起来等价于一次 reduce_scatter，规避单参数 numel 不可整除的问题 |
| 更新与回写 | `step()` 先 `_sync_grads()` 排空异步句柄，本地更新 `_shard`，再 `all_gather_into_tensor` 拼回 | 下一次 forward 需要所有 rank 的最新参数 |

**显存怎么算？** 忽略 padding，按 FP32。常驻：全量参数 4P + 本地参数副本 4P/W + 分片梯度 4P/W + 优化器状态（SGD 动量 4P/W，AdamW 两个矩 8P/W）。以带动量 SGD、W=2 为例约 **10P 字节**，低于 ZeRO-1 与普通 DDP 的 12P——省下的正是那份全量梯度。但注意两个瞬时回升：

- `overlap_comm=True` 时，异步 reduce 的输入 `seg_grad` 必须保活到 `step()` 的 `work.wait()`（存在 `_owner_pending`/`_non_owner_pending` 里），反向期间瞬时梯度显存会回升接近全量。这是"通信重叠换显存"的权衡；
- `no_sync()` 累积期间全量梯度驻留在各 `p.grad` 上（见下节），显存回到 DDP 水平，属预期行为。

**通信怎么算？** 每个梯度元素恰好被 reduce 一次到拥有者，梯度侧总通信量与 reduce_scatter 同阶（每 rank 约 \(\frac{W-1}{W}\Psi\)），约为 all_reduce 的一半；再加一次参数 all_gather（发 \(\Psi/W\)、收 \(\frac{W-1}{W}\Psi\)）。合计约 \(2\frac{W-1}{W}\Psi\)，低于 ZeRO-1 的 all_reduce + all_gather（约 \(3\frac{W-1}{W}\Psi\)）。本实现未分桶，消息数 = 参数个数 × 跨 shard 段数。

## 三、no_sync 与梯度累积

ZeRO-2 的 `no_sync` **不能照搬 ZeRO-1 的写法**。ZeRO-1 的 hook 是"先累加进全量 buffer，再决定是否通信"，跳过通信即可；本实现的 hook 是"拿到梯度立刻切段规约，然后 `p.grad = None`"，没有全量 buffer 可累积——若只跳过通信分支，梯度会被清掉而**静默丢失**。

本实现利用 `register_post_accumulate_grad_hook` 的语义：hook 触发时 autograd **已经把本次梯度累加进 `p.grad`**。因此：

```python
def hook(_p):
    if _p.grad is None:
        return
    if not self._require_grad_sync:
        return          # no_sync 期间：保留 p.grad，让 autograd 继续 +=
    grad_flat = _p.grad.detach().reshape(-1)
    _p.grad = None      # 同步路径：消费并清空，走切段规约
    ...
```

- 前 K−1 次 backward 在 `no_sync()` 内，hook 提前返回、不清梯度，多个 micro-batch 的梯度由 autograd 自动累加在 `p.grad` 上；
- 第 K 次正常反传，hook 看到的已是累积总和，走原有切段规约。规约是线性的，"先求和再 AVG"与"逐次 AVG 再求和"等价；
- 损失仍需除以 K（`loss / accum_steps`），通信再除以 W，得到 W×K 个 micro-batch 的平均梯度。漏除 K 会让等效学习率放大 K 倍（[grad_accum.md](grad_accum.md) 踩过的坑）。

## 四、如何验证与单进程等价

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero2_optim_test
```

测试在 rank 0 构造优化器**之前** `deepcopy(model)` 保存基线（构造后 `p.data` 已重指向 flat buffer 视图）。两条路径都用 SGD(lr=0.01, momentum=0.9)——带动量才有优化器状态，能同时检验状态分片的正确性。训练 3 个 epoch，每 epoch 1000 个样本。

| 用例 | 每个 rank 的 micro-batch（W=2） | 累积次数 K | 每次更新的全局样本数 |
|---|---:|---:|---:|
| `test_zero2_no_accum` | 32 | 1 | 64 |
| `test_zero2_acc` | 16 | 2 | 64 |

**数据对齐为什么成立？** [数据集](../data/random_data.py)按 `idx % W == rank` 交错切分。以 W=2、K=2 为例：rank r 的第 b 个 micro-batch 覆盖全局样本 `[32b+r, 32b+32+r)`（步长 2），两 rank 合并后 micro-batch b 恰为全局 `[32b, 32b+32)`；一次 step 的两个 micro-batch 合起来正好等于基线第 k 个 batch 的 `[64k, 64k+64)`，样本与顺序完全一致。

**尾部处理**：每 rank 31 个完整 micro-batch，K=2 时第 31 个只累积、不 step，下个 epoch 开头的 `zero_grad()` 将其丢弃——丢的是全局 `[960, 1000)`，恰好等于基线 `drop_last=True` 丢的 40 个样本。两条路径每 epoch 都更新 15 次、共 45 次。注意这个对齐依赖当前样本数与 batch 数的取值，换参数后需重新核对。

验收以 rank 0 逐参数 `torch.allclose(param, ref_param, atol=1e-5)` 为准（step 后 all_gather 保证各 rank 参数一致，只查 rank 0 是充分的）。不用 loss 曲线验收。

## 五、易错点与运行限制

1. **必须多进程运行**：实现只在 W>1 时注册梯度 hook，单进程下梯度进不了 `_shard_grad`，`step()` 等于空转，等价性断言必挂。须 `torchrun --nproc_per_node>=2`
2. **整除是隐式前提**：测试的 `mini_batch_size = batch_size // W // K`。若 `batch_size % (W*K) != 0`（如 `--nproc_per_node=3`），整除会悄悄把有效全局 batch 从 64 变成 60，等价性破坏且报错只是 param mismatch，难以定位
3. **分片边界与段偏移必须严格对齐**：`owner = cur // S`、`dst_off = cur - shard_start`。若按"整参数"理解所有权却按等长分片通信（如对单参数 pad 后 reduce_scatter），rank 收到的段与拥有的区间错位，会静默丢失梯度元素且不报错
4. **异步句柄与输入保活**：`overlap_comm=True` 时 `seg_grad` 存进 pending 列表保活到 `wait()`；提前释放会被内存复用写坏结果。`zero_grad()` 也先 `_sync_grads()` 排空残留句柄
5. **no_sync 的显存代价**：累积期间全量梯度驻留 `p.grad`，显存回到 DDP 水平；这是无全量 buffer 实现的预期 trade-off，DDP 的 no_sync 同样如此
6. **后端支持**：`ReduceOp.AVG` 需要后端支持（NCCL 支持；本机 gloo+CPU 部分版本报错，可退化 SUM + 手动除 W）。进程组每测试类只建一次，与其余测试约定一致