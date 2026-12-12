# all_reduce 练习

```bash
torchrun --nproc_per_node=2 -m unittest tinyllm.tests.all_reduce_test
```

## 语义

`dist.all_reduce(tensor, op)` 是**集合通信**:所有 rank 必须同时调用,
把各 rank 的 tensor 按 op 归约,结果**原地写回每个 rank** 的 tensor。

- `SUM`:各 rank 求和,DP 梯度同步的基础
- `MAX`:逐元素取最大
- 均值 = `SUM` 后 `div_(world_size)`(没有 MEAN op)

ring 实现下每 rank 收发数据量约 \(2\frac{W-1}{W}N\)(\(N\) 为张量元素数),
与 rank 数近似无关——这是它成为 DP 标准原语的原因。

## 测试走读(`tests/all_reduce_test.py`)

- `test_basic`:rank r 构造 `[1,2]*(r+1)`,分别验证 SUM / MAX / MEAN 三种归约结果
- `test_overlap`:`async_op=True` 发起异步 all_reduce,返回 `work` 句柄;
  在通信进行的同时做无关 matmul,最后 `work.wait()`。
  这就是 DDP"计算通信重叠"的最小模型

## NCCL 相关注意点(集群实测踩过)

1. **进程组一个测试类只建一次**:`setUpClass` init / `tearDownClass` destroy。
   每个用例反复 init/destroy 会复用 rendezvous key,引发 `ncclRemoteError`
2. `ncclRemoteError: remote process exited...` 是**次生错误**,
   根因在对端 rank(先挂/先退/失配),要看全部 rank 的日志找第一个死的;
   调试加 `NCCL_DEBUG=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL`
3. NCCL 下 `work.wait()` 只把通信流同步进当前流,**不阻塞 CPU**;
   要测真实重叠收益需 `torch.cuda.synchronize()` 或 CUDA event
4. 任何 rank 的 assert 失败都会跳过后续集合通信,导致其他 rank 卡死或报远端错误——
   多进程测试要意识到"一个 rank 挂,全体遭殃"