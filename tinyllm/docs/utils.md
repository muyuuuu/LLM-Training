# 基础工具集

无独立测试代码,被所有训练测试复用。本篇一次性介绍。

## `utils/seed.py` — `set_seed(seed=42, deterministic=True)`

统一随机性入口,**必须在创建模型和数据之前调用**:

- `PYTHONHASHSEED` / `random.seed` / `torch.manual_seed`
- 仅当 CUDA 可用时:`CUBLAS_WORKSPACE_CONFIG=":4096:8"`(固定 cuBLAS 归约顺序,消除 split-K 浮点不确定性;cuBLAS 只在首次创建 handle 时读取,之后再改无效)、`cuda.manual_seed_all`、`cudnn.deterministic=True / benchmark=False`
- `deterministic=True` 时开启 `torch.use_deterministic_algorithms(True)`

注意:同机同版本同设备才可要求逐位一致;跨设备/跨版本只能用 `allclose` 判定。

## `utils/logger.py` — `LLMLogger`

标准 logging 的薄封装,输出到 stdout,格式含时间/级别/名称。
多进程下每个 rank 各自打印,惯例是**只在 rank 0 打 PASS/进度日志**,避免刷屏。

## `utils/profiling.py` — `profile_step(device, print_log=True)`

上下文管理器,统计一段代码的耗时与显存峰值,结果写入 yield 出的 `metrics` 字典:

- CUDA 路径:先 `synchronize` 再记 CUDA event,退出时 `synchronize` 后取 `elapsed_time`;
  显存取 `max_memory_allocated`(活跃张量峰值)与 `max_memory_reserved`(缓存分配器显存池峰值),
  进入时 `reset_peak_memory_stats` 保证只统计本段
- CPU 路径:`perf_counter` 计时,显存项为 0

**allocated 与 reserved 的区别**:前者是张量真实占用,后者含分配器缓存的空闲块;
看"模型吃了多少显存"用前者,看"会不会 OOM"参考后者。

## `utils/dist.py` — `setup_dist()` / `destroy_dist()`

- 后端自动选择:有 CUDA 用 `nccl`,否则 `gloo`
- CUDA 时按 `LOCAL_RANK` 绑卡并返回对应 device
- **生命周期约定:每个测试类 `setUpClass` 建一次、`tearDownClass` 销一次**。
  禁止在每个用例的 setUp/tearDown 里反复 init/destroy——NCCL 下会复用 rendezvous key,
  快 rank 读到上一轮残留的 NCCL unique id,报 `ncclRemoteError`

## `data/random_data.py` — 两个 IterableDataset

- `RandomTrainDataset`:私有 `torch.Generator(seed)` 逐样本生成 `(x, y)`,
  不污染全局 RNG,多次迭代序列完全一致
- `RandomMultiRankDataset`:同样以固定 seed 生成**全量序列**,但只 yield
  `idx % dp_world_size == dp_rank` 的样本。
  关键设计:各 rank 用同一 seed 走同一序列再按模切分,等价于"全局 shuffle=False 顺序切分",
  这是 DP 与单进程基线可逐 batch 对齐的前提。`dp_world_size=1` 时退化为全量数据集,用作基线

## `model/demo_model.py` — `DemoModel(layer_num, num_classes)`

`feature`(若干 Linear(10,10)+ReLU)→ `sum(dim=1)` → `head`(Linear(10, num_classes))。
输入形状 `(B, 7, 10)`,输出 `(B, num_classes)`。

> **已知陷阱**:`[nn.Linear(10,10), nn.ReLU()] * (layer_num - 1)` 是列表乘法,
> 所有层引用**同一个 Linear 实例**(权重共享)。无论 layer_num 多大,
> 实际唯一参数只有 feature 的 110 + head 的 110 = 220 个。
> 计算参数量/显存时按 220 算;若要真正的多层网络,应改为推导式
> `[nn.Sequential(nn.Linear(10,10), nn.ReLU()) for _ in range(layer_num-1)]`。