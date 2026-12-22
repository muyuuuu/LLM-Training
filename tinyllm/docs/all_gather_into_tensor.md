# all_gather_into_tensor 练习

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_gather_into_tensor_test
```

## 语义

`dist.all_gather_into_tensor(output, input)` 是**集合通信**:所有 rank 必须同时调用,
把每个 rank 的分片 `input` 按 rank 顺序拼接,结果写入**每个 rank** 的 `output`。
通信结束后所有 rank 的 `output` 内容一致。

- `input`:本 rank 的分片,形状任意,但各 rank 的 numel 必须相同
- `output`:一整块连续 buffer,numel = `input.numel() * world_size`;
  rank r 的数据落在 `[r*n, (r+1)*n)` 区间(\(n\) 为分片元素数)
- 与 `dist.all_gather(tensor_list, input)` 的区别:后者输出是 W 个独立张量的列表,
  前者直接写单块 flat buffer,省一次拼接拷贝——正是 ZeRO/FSDP
  "扁平参数 buffer + view 重指向"方案需要的形态

它是 `reduce_scatter_tensor` 的逆操作:后者"规约后切分",前者"拼接后广播"。
两者组合即 all_reduce:`all_reduce = reduce_scatter + all_gather`。

ring 实现下每 rank 发送 \(\frac{N}{W}\)、接收 \(\frac{W-1}{W}N\)
(\(N\) 为 output 总元素数),收发总量与 rank 数近似无关。

## 在本仓库中的用途

ZeRO-1 的 `step()` 末尾:各 rank 只更新自己拥有的参数分片
`_shard`,随后

```python
dist.all_gather_into_tensor(self._zero_param, self._shard.data, group=self._group)
```

把更新后的分片拼回全量参数 buffer `_zero_param`。由于模型参数的 `p.data`
是指向该 buffer 的 view,gather 写完模型直接看到新权重,无需逐参数拷贝。
见 [zero1_optim.py](../zero/zero1_optim.py)。

[zero2_optim.py](../zero/zero2_optim.py) 的 `step()` 末尾同样直接
`all_gather_into_tensor(self._zero_param, self._shard.data, ...)`:它沿用
ZeRO-1 的等长扁平分片(末尾 pad 零),各 rank 分片等长,无需额外拼接拷贝;
梯度侧则用逐段 `reduce(dst=owner)` 手写 reduce_scatter 语义,见 [zero2.md](zero2.md)。

## 测试走读(`tests/all_gather_into_tensor_test.py`)

- `test_basic`:rank r 构造 `[3r, 3r+1, 3r+2]` 的分片,gather 后每个 rank
  都应得到完整的 `arange(3*W)`——验证"按 rank 顺序拼接、全体拿到同一结果"
- `test_async_op`:`async_op=True` 发起异步 gather,返回 `work` 句柄;
  通信进行的同时做无关 matmul,最后 `work.wait()` 再逐段校验
  rank r 的段全为 `r+10`。与 all_reduce 的 overlap 测试同构,
  是"计算通信重叠"的最小模型

## 易错点

1. **输入输出内存不能重叠**(本仓库实际踩过):`output` 与 `input`
   必须分属两块存储。若把分片参数直接建在 flat buffer 的 narrow view 上
   (`nn.Parameter(flat.narrow(...))`),gather 写入 output 时会同时覆写
   还在被读取的 input,**结果错乱且无任何报错**,等价性测试随机失败。
   修复:分片用 `.clone()` 隔离存储
   (`nn.Parameter(flat.narrow(...).clone())`),step 后由 gather 统一写回原 buffer
2. **整除约束**:output numel 必须恰为 input numel 的 W 倍,且各 rank
   分片等长。本仓库 ZeRO-1/2 均用等长扁平分片(末尾 pad 零)满足此约束;
   若按整参数划分所有权导致分片不等长,需先 pad 到 max_shard,gather 完
   再按真实长度拷回;`reduce_scatter_tensor` 同样要求输入 numel 能被 W 整除
3. **结果脱离 autograd 图**:gather 拼出的张量不在计算图内,
   若想对分片参数做可微的前向(ZeRO-3/FSDP 风格),需自定义 `autograd.Function`
   在 backward 里补通信;本仓库 ZeRO-1/2 只在 `no_grad` 下同步权重,不受影响
4. NCCL 下 `work.wait()` 只把通信流同步进当前流,**不阻塞 CPU**;
   进程组每测试类只建一次等注意事项与 [all_reduce.md](all_reduce.md) 相同