# 标准训练(基线)

```bash
python3 -m unittest tinyllm.tests.stand_train_test.TestDemoModel
```

## 目的

建立**单卡、单进程、全量 batch** 的训练基线。后续梯度累积、数据并行的最终参数
都要和这条路径对齐(`allclose`, atol 1e-6),所以本篇的每个细节都是"对齐清单"的一部分。

## 训练循环逻辑(`tests/stand_train_test.py`)

```
set_seed(seed)                     # 先固定随机性
model / dataset / loader / SGD     # 再创建模型与数据(drop_last=True)
每个 epoch、每个 batch:
    zero_grad → forward → cross_entropy → backward → step
```

对齐要素:

- `shuffle=False, drop_last=True`:样本顺序与切分完全确定
- `set_seed` 在模型创建前:初始权重可复现
- `DemoModel` 无 dropout 等随机层:前向确定
- epoch 2 用 `profile_step` 包住(warm up 后再测),拿到耗时与显存峰值基线

## 训练期显存占用(fp32 + SGD)

| 项 | 大小 | 生命周期 |
|---|---|---|
| 参数 | \(4\Psi\) 字节 | 常驻 |
| 梯度 | \(4\Psi\) 字节 | 首次 backward 后常驻(`zero_grad` 默认只清零不释放;`set_to_none=True` 可释放) |
| 优化器状态 | SGD 无动量为 0;带 momentum 为 \(4\Psi\);Adam 为 \(8\Psi\) | 首次 step 后常驻 |
| 激活 | \(A(B)\),随 batch 与层数线性增长 | forward 产生,backward 逐层释放,**backward 前是峰值** |
| 临时 buffer / cuBLAS workspace / 分配器缓存 | 若干 | 杂项 |

峰值近似:

$$
M_{peak} \approx 4\Psi + 4\Psi + M_{optim} + A(B)
$$

用 `profile_step` 的 `max_allocated_mb` 验证:换更大 batch,只有 \(A(B)\) 项涨——
这就是下一篇梯度累积的切入点。