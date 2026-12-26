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
| 参数释放 | 前向结束和参数梯度累加完成后调用 `_release`，引用归零时 `p.data` 置空 | 共享参数的多次反向调用共用一个引用。未产生梯度的参数在 `step` 或 `zero_grad` 时释放 |
| 梯度规约 | 参数级 post-accumulate hook：`reduce(grad, dst=owner, SUM)`，owner 以 `alpha=1/W` 累进 `_shard_grad` | 整参数所有权下无需切段，逐参数定向规约 |
| 更新 | `step()` 排空异步句柄 → `_shard.grad = _shard_grad` → 本地 `optim.step()` | **不做参数 gather**：下次物化直接从更新后的 `_shard` 读，权重自然传播 |

### 2.1 Hook 在什么时候注册？

`Zero3Optim.__init__()` 先广播初始权重、划分所有权、建立本地分片，再把原参数的 `p.data` 换成空占位。初始化引用计数和句柄列表后，构造函数调用一次 `_register_hooks()`。**注册只发生一次，回调随每次计算触发**。替换 `p.data` 保留了原来的 `Parameter` 对象，因此后续物化无需重新注册。

| 注册对象 | 注册方法 | 回调入参 | 触发时机 | 操作 |
|---|---|---|---|---|
| 模块 | `register_forward_pre_hook` | `(module, inputs)` | 进入模块的 `forward` 前 | 逐参数调用 `_acquire` |
| 模块 | `register_forward_hook` | `(module, inputs, output)` | 模块返回输出后 | 逐参数调用 `_release` |
| 模块 | `register_full_backward_pre_hook` | `(module, grad_output)` | 输出梯度到达，模块即将做反向计算 | 仅当 `_active_refs[p] == 0` 时取得引用 |
| 叶子参数 | `register_post_accumulate_grad_hook` | `(p)` | autograd 已把本次梯度累加到该参数的 `p.grad` | 释放已有的反向引用，再决定是否规约梯度 |

`model.modules()` 按模块对象去重。`module.parameters(recurse=False)` 只取当前模块直接持有的参数，避免父容器重复处理子层。没有可训练参数的模块（如 ReLU）直接跳过。所有注册句柄都保存在 `_hook_handles` 中，`remove_hooks()` 可统一注销。训练时用 `model(x)`，直接调用 `model.forward(x)` 会绕过该模块自己的调用钩子。

以 [DemoModel](../model/demo_model.py) 的 `layer_num=20, num_classes=10` 为例，19 个特征层和 1 个输出层各有独立的 weight 和 bias。共 2,200 个标量、40 个参数张量，注册 20 × 3 个模块 hook 和 40 个参数 hook。这里的注册数与实际触发次数要分开看。

### 2.2 跟踪一个 Linear 的权重

以一次同步训练中的 `Linear(10, 10).weight` 为例。表中只跟踪这一个参数，假设它在本次前向中使用一次，且没有其他活跃引用。

| 事件 | `_active_refs[p]` | `p.data.shape` | 梯度与权重的去向 |
|---|---:|---|---|
| 构造完成、清梯度后 | 0 | `[0]` | owner 的 `_shard` 保存权重，`p.grad` 为空 |
| 前向 pre hook | 0 → 1 | `[10, 10]` | 从 all_gather 结果中取 owner 的权重 |
| 前向 hook | 1 → 0 | `[0]` | 模块已返回输出，解除 `p.data` 对完整权重的引用 |
| 反向 pre hook | 0 → 1 | `[10, 10]` | 再次物化，记录反向引用 |
| `AccumulateGrad` | 1 | `[10, 10]` | autograd 把梯度写入或累加到 `p.grad` |
| 参数 post-accumulate hook | 1 → 0 | `[0]` | 先释放权重，再用独立的 `p.grad` 做规约，最后清空 `p.grad` |
| `step()` | 0 | `[0]` | owner 用 `_shard_grad` 更新 `_shard`，下次物化读到新值 |

**前向已经释放了权重，为什么反向还要再释放一次？** 因为前向和反向各调用了一次 `_acquire(p)`，两次 `_release(p)` 分别归还各自取得的引用。

忽略偏置，Linear 的前向计算是 $Y = XW^T$。设上游传来的输出梯度为 $dY$，反向计算中，权重梯度 $dW = dY^T X$ 只需要输入和输出梯度，但向前一层传递的输入梯度 $dX = dY W$ 仍需要完整权重 $W$。

前向结束时，`fwd_hook` 已经把 `p.data` 置空。反向开始时，`bwd_pre_hook` 再次通过 `all_gather` 物化权重。参数梯度累加完成后，规约只需要 `p.grad`，所以参数 hook 可以立即释放这次物化的权重。若省略这次释放，完整权重会随反向计算逐层堆积，直到 `step()` 或 `zero_grad()` 清理剩余引用。

`_acquire` 只在引用数从 0 变为 1 时通信。`_release` 在最后一个引用归还时把 `p.data` 置空。**置空只解除这个引用**，如果 autograd 为反向计算保存了张量或视图，底层存储仍可能存活。判断实际显存峰值需要结合内存测量。

### 2.3 为什么反向释放放在参数 hook 中？

旧实现把释放逻辑挂在 `register_full_backward_hook` 上，先后暴露了两个独立问题。

**第一处是回调签名，表现为 `_active_refs[p]` 抛出 `KeyError`。**

```python
# 旧实现
def bwd_post_hook(_mod, _grad_in, ps=params):
    for p in ps:
        self._release(p)
```

循环里用 `ps=params` 是为了在定义回调时绑定当前模块的参数列表。PyTorch 实际调用 `hook(module, grad_input, grad_output)`，第三个位置实参覆盖了 `ps` 的默认值。于是循环遍历输出梯度元组，拿梯度 Tensor 去查以原始 Parameter 为键的字典。即使形状相同，它们也是不同对象。

**第二处是释放时机，补齐签名后仍可能出现尺寸不匹配。** 写成 `def bwd_post_hook(_mod, _grad_in, _grad_out, *, ps=params)` 可以修正参数绑定，但模块 hook 关注的是输入和输出梯度。通常它在输入梯度算出时触发。如果所有输入都不需要梯度，它会在输出梯度算出时触发。如果输出也都不需要梯度，则不会触发。

训练数据默认不需要梯度，第一层 Linear 的权重却需要梯度。此时旧实现可能走下面这条路径。

```text
输出梯度到达 → 反向 pre hook 物化 weight [10, 10]
             → 模块 full backward hook 提前把 weight 置为 [0]
             → 参数梯度 [10, 10] 到达 AccumulateGrad，可能出现尺寸冲突
```

当前实现移除了模块的 full backward **后置** hook，保留反向 pre hook。参数的 post-accumulate hook 收到的是叶子参数 `p` 本身，触发时 `p.grad` 已更新。这就给出了释放该参数所需的时机，无须猜测模块输入是否需要梯度。

### 2.4 同一层调用多次，引用如何配平？

旧版 `[nn.Linear(10, 10), nn.ReLU()] * 19` 复制了对象引用，19 次特征计算共用一个 Linear。加上输出层，全模型只有两套权重和偏置，共 220 个标量。当前 DemoModel 在循环内逐层创建实例。仍可用 `layer(layer(x))` 单独验证共享参数的行为。

- **前向**每次调用各有一对取得和释放操作。连续调用两次，引用数依次为 `0 → 1 → 0 → 1 → 0`。
- **反向**在一次普通的 `loss.backward()` 中，两次调用都会触发反向 pre hook，但同一个叶子参数只在汇总两条路径的梯度后触发一次 post-accumulate hook。若取得两次、释放一次，引用数会停在 1。
- **去重**依赖前向和反向不交叠。前向引用已全部释放，因此反向 pre hook 只在 `_active_refs[p] == 0` 时取得引用，后续调用复用该引用，梯度累加完成后释放。`step()` 和 `zero_grad()` 会调用 `_release_unused_params()` 扫描所有参数，释放未产生梯度的参数所持有的引用。

### 2.5 显存与通信开销

**显存怎么算？** 忽略临时量，按 FP32。常驻：参数分片 4P/W + 梯度分片 4P/W + 优化器状态（SGD 动量 4P/W，AdamW 8P/W）。带动量 SGD、W=2 时约 **6P 字节**，低于 ZeRO-2 的 10P 与 DDP 的 12P。还需计入同时存活的物化参数、反向保存的张量和通信临时量。物化含 m 个元素的参数时，list all_gather 的输出占 W×m 个元素，返回后只保留 owner 的 m 个元素。`no_sync` 累积期间全量梯度驻留 `p.grad`，与 ZeRO-2 同样是预期 trade-off。

**通信怎么算？** 多卡同步路径下，若每个参数每个 micro-batch 只用一次且都产生梯度，每次更新累积 K 批，则每个参数有 2K 次 all_gather 和 1 次 reduce。20 层模型每个 rank 在 K=1 时调用 40 × 3 = 120 次集合通信，K=2 时调用 40 × 5 = 200 次。这里不含初始化和验收。实际传输量还取决于 W 和集合通信算法，all_gather 也会传送非 owner 的占位数据。

## 三、no_sync 与梯度累积

与 ZeRO-2 同款：hook 在清空 `p.grad` **之前**检查 `_require_grad_sync`，no_sync 期间提前 return 保留梯度，让 autograd 跨 micro-batch 累加；最后一次 backward 对累积总和做定向规约（规约线性，先求和再除 W 等价）。损失仍须除以 K。

以 K=2 为例，两次反向都先释放权重，再检查 `_require_grad_sync`。每批损失都除以 2，记同一 rank 上两批各自产生的梯度为 g₁、g₂。

| 反向结束时 | `p.data` | `p.grad` | owner 的 `_shard_grad` 对应切片 |
|---|---|---|---|
| 第 1 批，`no_sync()` | 空占位 | 保留 g₁ | 不变 |
| 第 2 批，正常同步 | 空占位 | 规约后清空 | 加上各 rank 上 (g₁ + g₂) 的平均值 |

两批之间不能调用 `zero_grad()`，否则会丢掉 g₁。`no_sync()` 只跳过梯度规约，前向和反向物化仍需 all_gather，释放本身是本地操作。

## 四、如何验证与单进程等价

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.zero3_optim_test
```

`test_backward_releases_parameters` 用同一个 Linear 连续计算两次，分别在 `no_sync()` 和同步反向结束后检查每个参数引用数为 0、`numel()` 为 0。`test_unused_parameter_release` 检查 `step()` 和 `zero_grad()` 能否释放未产生梯度的参数。另两个用例检查训练结果。

等价性测试结构与 [zero2_optim_test.py](../tests/zero2_optim_test.py) 一致：rank 0 在构造优化器**之前** `deepcopy(model)`（构造后 `p.data` 已是空占位），SGD(lr=0.01, momentum=0.9)，3 epoch × 1000 样本。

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
5. **引用计数与共享模块**：`modules()` 按对象去重，若重复调用同一个 Linear，只注册一组 hook。`_active_refs` 让多次调用共用一次反向物化，`recurse=False` 防止父子模块重复覆盖同一参数。
6. **集合通信顺序一致**：物化 gather 与梯度 reduce 都是集合操作，所有 rank 的模块执行顺序必须一致，否则死锁；进程组每测试类只建一次
7. **step 后没有 gather 不是漏了同步**：权重更新通过"下次物化读 `_shard`"传播，这是 ZeRO-3 与 ZeRO-1/2（step 末尾拼回全量 buffer）的关键区别
8. **后端与进程数**：建议 `torchrun --nproc_per_node=2` 验证（单进程无法覆盖跨 rank 规约）；gloo/NCCL 注意事项同其余测试
