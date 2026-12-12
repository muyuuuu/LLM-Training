# 梯度累积(Gradient Accumulation)

```bash
python3 -m unittest tinyllm.tests.grad_accum_test.TestGradAccumulation
```

## 一、模型训练期间有哪些显存占用

fp32 训练、参数量 \(\Psi\)、batch size \(B\):

| 项 | 大小 | 是否随 batch 变化 |
|---|---|---|
| 参数 | \(4\Psi\) | 否 |
| 梯度 | \(4\Psi\) | 否(形状同参数) |
| 优化器状态 | SGD: 0 / momentum: \(4\Psi\) / Adam: \(8\Psi\) | 否 |
| **激活** | \(A(B)\),每层 forward 的中间结果,backward 要用 | **是,近似线性** |

混合精度 + Adam 时常数项变成著名的 \(16\Psi\)(fp16 参数 2 + fp16 梯度 2 + fp32 master 权重 4 + momentum 4 + variance 4),
激活项不变。

**关键观察**:前三项只跟模型大小有关,只有激活跟 batch 挂钩。

## 二、为什么要累积

想要大 batch(梯度噪声小、训练稳),但 \(A(B)\) 装不下。
梯度累积把一个大 batch 拆成 \(k\) 个 micro-batch **串行**跑:

- 每个 micro-batch 只产生 \(A(B/k)\) 的激活,backward 完即释放
- 梯度靠 autograd 的累加语义攒在 `.grad` 里(不 `zero_grad` 就一直加)
- 攒满 \(k\) 个才 `step + zero_grad`

峰值显存从 \(4\Psi + 4\Psi + M_{optim} + A(B)\) 降为

$$
M_{peak} \approx 4\Psi + 4\Psi + M_{optim} + A(B/k)
$$

代价:一次参数更新要跑 \(k\) 次 forward/backward,时间换空间。
它也是后续 DP 中 `no_sync` 的基础——先本地攒,攒够再通信。

## 三、数学推导:为什么 loss 必须除以 k

大 batch 的 mean loss 及其梯度:

$$
L = \frac{1}{B}\sum_{i=1}^{B} \ell_i, \qquad
g = \nabla L = \frac{1}{B}\sum_{i=1}^{B} \nabla \ell_i
$$

把 \(B\) 均分为 \(k\) 个 micro-batch,每个大小 \(m = B/k\)。
PyTorch 的 `cross_entropy` 默认 `reduction='mean'`,第 \(j\) 个 micro-batch 给出的是**自己的均值**:

$$
g_j = \frac{1}{m}\sum_{i \in \text{mb}_j} \nabla \ell_i
$$

直接累加会放大 \(k\) 倍:

$$
\sum_{j=1}^{k} g_j = \frac{k}{B}\sum_{i=1}^{B} \nabla \ell_i = k \cdot g
$$

等效学习率放大 \(k\) 倍,多步 SGD 后轨迹指数级发散(实测误差远超 1e-7 的浮点量级)。
修正:backward 前 `loss /= k`,则

$$
\sum_{j=1}^{k} \frac{g_j}{k} = g
$$

与一次大 batch 完全等价(仅剩求和顺序带来的浮点误差)。

## 四、代码逻辑走读(`tests/grad_accum_test.py`)

等价性实验设计:

1. `model_std` 与 `model_acc = deepcopy(model_std)`:初始权重逐位一致
2. 同一 dataset,两个 loader:`batch_size=32` vs `micro_batch_size=16`,
   均 `shuffle=False, drop_last=True` → 样本切分顺序对齐
3. 两条路径各训 4 epoch,SGD lr 相同

累积路径核心(`train_func_acc`):

```python
optim_acc.zero_grad()                      # 组边界清零
for enum, (data, label) in enumerate(loader_acc):
    loss_acc = cross_entropy(pred, label)
    loss_acc /= num_accumulation_steps     # ← 关键:按 k 归一化
    loss_acc.backward()                    # 梯度累加进 .grad,不 step
    if (enum + 1) % num_accumulation_steps == 0:
        optim_acc.step()                   # 攒满 k 个才更新
        optim_acc.zero_grad()
```

验收:逐参数 `max|std - acc| < 1e-6`。

## 五、易错点清单

- 忘除 \(k\) → 等效 lr 放大,误差爆炸(本仓库实测踩过)
- 中途 `zero_grad` → 白攒
- 每个 micro-batch 都 `step` → 变成小 batch 训练,不是累积
- 对齐实验忘了 `drop_last` / `shuffle` 一致、忘了 deepcopy 初始权重