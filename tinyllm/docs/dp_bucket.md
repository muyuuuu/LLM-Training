# DP 梯度分桶(Gradient Bucketing)

对应代码:`comm/bucket.py`(Bucket / BucketManager)与 `engine/data_parallel.py` 的 `TinyDDP`。
前置阅读:[data_parallel.md](data_parallel.md)(逐参数 hook 版 DDP)。

## 一、为什么要分桶

逐参数 all_reduce(上一阶段的写法)有两个性能问题:

1. **小消息延迟主导**:每次集合通信有固定开销(NCCL kernel 启动 + rank 间同步,数十 µs 量级)。
   一个 bias 只有几十个元素,通信时间和 1MB 的权重几乎一样——带宽完全没用上。
   模型有几百个参数张量,就是几百次"延迟付费"。
2. **消息数量 = 参数数量**:launch 开销和同步次数都随参数量线性增长。

分桶的做法:把多个参数的梯度**拼进一块连续的大 buffer**,凑齐一桶发一次通信。
消息数从"参数个数"降到"总梯度量 / 桶大小",每条消息都足够大、能吃满带宽。

## 二、机制走读

```
构造期:
  参数按 backward 就绪顺序(≈逆序)排列 → 切成若干桶
  每桶分配一块连续 flat buffer(grad_data)
  param.main_grad = buffer.narrow(0, start, len).view(param.shape)   # 视图,零拷贝

backward 中(每个参数的 post_accumulate_grad_hook):
  param.main_grad.add_(param.grad)   # 散梯度累加进连续 buffer
  param.grad = None                  # 释放零散梯度,避免双份常驻
  bucket.mark_param_ok(param)        # 计数
  整桶凑齐 → dist.all_reduce(buffer, AVG, async_op=True)   # 异步,不等

backward 结束、step 之前:
  所有 bucket.wait()                 # 等通信完成
  param.grad = param.main_grad       # 挂回视图,标准优化器直接用
```

三个关键设计:

- **连续 buffer + 视图**:`main_grad` 不是新分配的张量,是 flat buffer 的一段视图。
  通信只认连续内存,这是"必须开 buffer"的根本原因;视图让参数侧零拷贝。
- **逆序分桶**:backward 先算最后一层。把先就绪的参数放进前面的桶,
  第一桶最早凑齐、最早发通信,和仍在进行的 backward 重叠。
  PyTorch DDP 还会把**第一个桶做小**(默认 1MB,其余 25MB),进一步提前首次通信。
- **异步 + 延迟 wait**:通信发出后不阻塞,backward 继续算;
  直到 `optimizer.step()` 前才统一 wait——这是重叠的全部来源。

## 三、桶多大合适

桶大小是**通信效率**和**重叠窗口**的权衡:

| 桶太小 | 桶太大 |
|---|---|
| 消息多,延迟/launch 开销占比高 | 一桶要等很多参数就绪,通信发得晚 |
| 带宽利用率低(小于几 MB 吃不满 NVLink/IB) | 极端情况退化成"backward 全算完才开始通信",重叠归零 |
| 重叠机会多(发得早) | buffer 峰值显存不变(总量恒为全量梯度),但单块更大 |

经验值:

- **25MB 是 PyTorch DDP 的默认值**,也是本仓库 `BucketManager` 的默认值,
  对大多数模型是带宽与重叠的平衡点,先用它
- 首桶调小(1MB 量级)让第一次通信尽早发出
- 小模型(总梯度不足一桶)分桶无收益,桶数=1 即可
- 调优判据:profiling 看 backward 结束后还要等多久(`wait` 耗时)。
  wait 很长 → 通信没被计算盖住,考虑减小桶;通信本身耗时占比高且消息碎 → 增大桶

## 四、桶与层的边界关系

先明确不变量:**一个参数完整属于且仅属于一个桶**(参数是原子单位,不跨桶切);
层和桶之间没有任何对齐约束。由此:

**一个桶装下整个模型?**
正确性没问题,消息数也最少,但**重叠完全消失**:整桶要等最后一个参数
(最先 forward 的那层)就绪才能发,通信整体暴露在 backward 之后的关键路径上。
等价于"算完再同步",只比分桶前省了消息数,丢了流水线。这就是"效率低"的确切含义——
不是通信慢,是**通信没法藏在计算后面**。

**一个层的参数分在不同桶?**
完全允许,无正确性影响。影响只在调度:该层的梯度分两次通信,
两个桶各自凑齐各自发。只要桶的排列仍遵循就绪顺序,重叠不受损。

**一个桶装多个层?**
常态,也是期望行为。注意桶的触发条件是"**桶内最后一个**参数就绪",
所以桶内混入就绪时间差异大的参数时,早就绪的参数要等晚就绪的——
桶内"头阻塞"。这正是逆序分桶的意义:让同桶参数的就绪时间尽量接近。

**超大参数(单参数 > 桶上限)?**
需要单独成桶(或允许桶超限),否则分桶逻辑死循环/越界。
大模型的 embedding / lm_head 常触发这种情况,实现时要显式处理。

## 五、DDP 是空间换时间吗?显存怎么降

先拆清楚两笔账:

1. **梯度本身(\(4\Psi\))不是 DDP 的开销**——单卡训练也要存梯度,这是训练的固有成本。
2. **DDP 的额外开销**是:连续 flat buffer(又一份全量梯度)+ 通信临时 buffer。
   若 hook 里不释放 `param.grad`,峰值会出现"散梯度 + bucket buffer"双份。

所以"空间换时间"的说法对 bucket buffer 成立:多花一份梯度显存,
换消息合并与计算通信重叠。但这份开销可以优化掉——
本仓库 hook 里 `main_grad.add_(param.grad); param.grad = None`、
step 前 `param.grad = main_grad`(视图),全程只有一份梯度存储,
等价于 PyTorch DDP 的 `gradient_as_bucket_view=True`。

成熟降显存方案(按作用对象分类):

| 方案 | 砍哪一项 | 每 rank 常驻(fp32+Adam 基线 \(16\Psi\)) |
|---|---|---|
| `gradient_as_bucket_view` / 本仓库 main_grad 视图 | bucket 双份梯度 | 消除额外 \(4\Psi\) |
| bf16/fp16 梯度通信与存储 | 梯度字节数减半 | 梯度项 \(4\Psi \to 2\Psi\) |
| ZeRO-1 | 优化器状态切分 | \(8\Psi + 8\Psi/W\) |
| ZeRO-2 | + 梯度切分(reduce_scatter 替代 all_reduce) | \(4\Psi + 12\Psi/W\) |
| ZeRO-3 / FSDP | + 权重切分 | \(16\Psi/W\) + 临时 gather buffer |
| ZeRO-Offload | 优化器状态/梯度放 CPU 内存 | GPU 侧进一步降,代价是 PCIe 带宽 |
| 激活检查点 | 激活 \(A(B)\)(正交手段) | 与上面任意方案叠加 |

注意梯度累积(no_sync)**不省梯度显存**,它省的是激活;
ZeRO 系列才是"梯度/优化器/权重冗余"的正解,也是路线图下两站。

## 六、实现检查清单(当前 WIP 对照)

- [ ] `bucket.py` 补 `import torch.distributed as dist`(当前 NameError)
- [ ] `BucketManager.__init__` 保存 `_bucket_size` / `_grad_dtype` 并调用 `_create_buckets`
- [ ] 分桶边界:超限时 `bucket_size` 归零重计;`max_buckets` 累加式会重复计数;
      `range(bucket_idx)` 漏最后一个桶;`BucketInfo` 是 dataclass,不能直接元组解包
- [ ] 统一命名:`Bucket.mark_param_ok` vs `TinyDDP` 调用的 `mark_param_ready`
- [ ] `TinyDDP` 补 `Bucket` 导入与 `_initialize_buckets` 实现;补 `no_sync`(梯度累积必需)
- [ ] 单参数超桶上限的兜底
- [ ] 测试:与逐参数版 DataParallel 及单进程基线三方 `allclose`;
      profiling 对比 wait 耗时验证重叠收益