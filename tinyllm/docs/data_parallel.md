# 数据并行(DataParallel,手写 DDP 语义)

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.data_parallel_test
```

## 一、原理

数据并行 = **模型全量复制,数据切分**:

- 每个 rank 持有完整模型副本(参数、梯度、优化器状态都是全量)
- 全局 batch 均分给各 rank,各自 forward/backward 得到**本地梯度**
- 对梯度做一次 all_reduce 求均值,各 rank 用**相同的平均梯度**更新
- 初始参数一致 + 每步梯度一致 ⇒ 参数永远一致,无需同步参数

数学上,设 \(W\) 个 rank、每 rank 本地 mean 梯度 \(g_r\):

$$
g = \frac{1}{W}\sum_{r=1}^{W} g_r
$$

当各 rank 的 micro-batch 等大时,这恰好等于全局大 batch 的 mean 梯度——
所以 DP 与单进程大 batch 训练**数学等价**。

显存视角:DP **不省任何显存**(每 rank 都是全量副本),它买的是吞吐
(一步吃下 \(W\) 倍数据)。冗余的优化器状态/梯度/参数,正是后续 ZeRO/FSDP 要切的东西。

## 二、实现走读(`engine/data_parallel.py`)

只用通信原语手写,不用官方 DDP。三个机制:

**1. 构造时 broadcast 参数**:`_init_broadcast_parameters` 把 rank 0 的参数
broadcast 给所有 rank,保证起点一致(等价性前提)。

**2. 梯度 hook 同步**:`register_post_accumulate_grad_hook` 给每个参数挂钩子。
hook 在 backward 内部、**该参数梯度累加完成的瞬间**同步触发(顺序≈forward 反序,
与注册顺序无关),执行:

```python
dist.all_reduce(param.grad, op=SUM, group)
param.grad.div_(world_size)
```

逐参数触发意味着后面层还在算梯度时,前面已就绪参数的通信已经发出——天然的计算通信重叠。

**3. `no_sync()` 上下文**:把 `_require_backward_grad_sync` 置 False,
hook 实时读该标志直接 return(梯度照常累加,只是不通信);退出时恢复旧值。
`try/finally` 保证异常也能恢复;保存旧值而非硬编码 True,支持嵌套。
用于梯度累积:前 \(k-1\) 个 micro-batch 在 `no_sync` 里本地攒,
最后一个在外面触发对**完整累积梯度**的一次 all_reduce。

执行时序:

```
with no_sync():          # flag=False
    loss.backward()      # 每个参数:累加梯度 → hook(读 flag,跳过通信)
                         # __exit__:flag 恢复 True
...
loss.backward()          # 累积边界:hook 正常 all_reduce + div
optim.step(); zero_grad()
```

## 三、测试的等价性设计(`tests/data_parallel_test.py`)

全局 batch 64 的三种视角完全对齐:

```
基线:  rank0 单进程,batch=64,全量 1000 样本
DP:    world_size=2 × 累积 k=2 × micro_batch=16 = 64
```

- `RandomMultiRankDataset` 按 `idx % W == rank` 切分,同一 seed 同一序列,
  与基线的顺序切分逐样本对齐
- 每 micro-batch `loss / k`,hook 里 `all_reduce / W`,
  两级归一化后恰好等于全局 64 样本的 mean 梯度
- `drop_last=True` + epoch 开头 `zero_grad`:每 rank 500/16=31 个 micro-batch,
  凑不满组的最后 1 个在 no_sync 中只攒不通信,下 epoch 清零丢弃;
  双方都是每 epoch 15 次更新,严格对齐
- 基线模型在 `DataParallel(model)` 构造(broadcast)**之前** deepcopy,
  训 3 epoch 后逐参数 `allclose(atol=1e-6)`

## 四、易错点清单

- `no_sync` 条件写反(需要同步时反而 no_sync)→ 永远在错误时机通信
- 忘记 loss/k 或 hook 里忘 div_(W) → 等效 lr 放大
- 同步边界忘 step/zero_grad → 梯度跨组累加
- 每个用例 init/destroy 进程组 → NCCL ncclRemoteError(见 all_reduce 篇)