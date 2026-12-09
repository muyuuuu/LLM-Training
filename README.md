# 大模型分布式训练学习

预备：创建随机数据集 `data/random_data.py`，简易模型 `data/demo_model.py` 和随机种子设置 `utils/seed.py`。

## 任务

1. 实现标准训练。`python3 -m unittest tinyllm.tests.stand_train.TestDemoModel`
2. 实现梯度累积。


# Reference

1. [How to Scale Your Model](https://jax-ml.github.io/scaling-book/)
2. [LLM training puzzles](https://github.com/srush/LLM-Training-Puzzles)
2. [picotron](https://github.com/huggingface/picotron)
3. [大模型训练](https://huggingface.co/spaces/Gantrol/ultrascale-playbook-zh-cn)
4. [调试](https://github.com/stas00/ml-engineering)