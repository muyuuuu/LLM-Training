# reduce 与 reduce_scatter 练习

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.reduce_scatter_test
```

[测试代码](../tests/reduce_scatter_test.py)按渐进顺序先练 `dist.reduce`，再练 `dist.reduce_scatter_single`。

## 语义

三个规约类原语的区别在于**结果落在谁手里**：

| 原语 | 结果位置 | 每个 rank 拿到什么 |
|---|---|---|
| `reduce(tensor, dst)` | 仅 dst 一个 rank | dst 拿全量规约结果，其余 rank 的输入被当作临时 buffer |
| `all_reduce(tensor)` | 所有 rank | 每个 rank 都拿全量规约结果 |
| `reduce_scatter_single(output, input)` | 所有 rank，各拿一片 | rank r 只拿规约结果的第 r 个分片 |

`reduce_scatter_single` 是**集合通信**：所有 rank 必须同时调用。输入是 numel 为 \(N\) 的张量，输出是 numel 为 \(N/W\) 的分片；先对 W 个 rank 的输入逐元素规约，再把结果按 rank 顺序切成 W 片分发。

- **整除约束**：\(N\) 必须能被 W 整除，`output.numel() == input.numel() // W`
- **命名沿革**：`reduce_scatter`（输入为张量列表，旧接口）→ `_reduce_scatter_base`（私有，已废弃）→ `reduce_scatter_tensor` → `reduce_scatter_single`（新版 PyTorch 的现用名，与 `reduce_scatter_tensor` 语义相同）。旧版本环境若无 `reduce_scatter_single`，换用 `reduce_scatter_tensor` 即可
- **互逆与组合**：`reduce_scatter` 与 [all_gather_into_tensor](all_gather_into_tensor.md) 互逆；`all_reduce = reduce_scatter + all_gather`

**通信量怎么算？** ring 实现下 reduce_scatter 每 rank 发送、接收各 \(\frac{W-1}{W}N\)，恰为 all_reduce（\(2\frac{W-1}{W}N\)）的一半——这正是 ZeRO-2 用它替代 all_reduce 规约梯度的理论依据：每个 rank 只需要自己负责的那片平均梯度，没必要让全量结果在每张卡上都落一份。

`reduce` 则把全量结果汇聚到单个 dst，通信与显存压力集中在 dst 上；W 个不同 dst 的 reduce 组合起来，就等价于一次 reduce_scatter。

## 在本仓库中的用途

[zero2_optim.py](../zero/zero2_optim.py) 的 backward hook 没有直接调用 `reduce_scatter_single`，而是**逐段 `dist.reduce(seg, dst=owner, op=AVG)` 手写等价语义**：每个参数的梯度按 shard 边界切段，每段规约到拥有该区间的那个 rank。原因有二：

1. `reduce_scatter_single` 要求输入 numel 被 W 整除，而单个参数的 numel 一般不满足；
2. 若对单个参数 pad 后单独 reduce_scatter，rank r 拿到的是"该参数内部"的第 r 段，与它实际拥有的"全局 flat 第 r 个 shard 区间"错位，会**静默丢失梯度元素**（详见 [zero2.md 易错点](zero2.md#五易错点与运行限制)）。

## 测试走读(`tests/reduce_scatter_test.py`)

- `test_basic_reduce`：每个 rank 构造相同的 `arange(W)`，对每个 dst 轮流做 `reduce(SUM)`。W 个 rank 的第 dst 号元素都是 dst，求和后 dst 上应得 `W * dst`。每轮先 `clone()` 再规约——reduce 会**原地写回输入**，不 clone 的话第二轮的输入已被上一轮污染
- `test_basic_reduce_scatter`：输入 `arange(W)`（float32），输出形状 `(1,)`。rank r 收到所有 rank 输入的第 r 号元素之和，即 `W * r`；用 `allclose` 校验。这是"规约后切分、各拿一片"的最小验证

## 易错点

1. **reduce 原地写回输入**：非 dst 的 rank 输入内容也会被通信过程改写，不能假设规约后输入不变；需要复用时先 clone
2. **整除与边界对齐**：reduce_scatter 的分片按扁平下标等长切，边界可以落在参数中间。上层若按"整参数"理解所有权而按"等长分片"通信，就会错位丢元素，且无任何报错
3. **后端支持差异**：`ReduceOp.AVG` 与 reduce_scatter 类原语对后端有要求（NCCL 支持较好；本机 gloo+CPU 在部分版本会报错）。报错时可退化为 SUM + 手动除以 W，或改用 reduce(dst) 路线
4. **集合通信顺序一致**：所有 rank 必须以相同顺序发起同组通信，否则死锁；进程组每测试类只建一次（`setUpClass`/`tearDownClass`），与 [all_reduce.md](all_reduce.md) 的约定相同