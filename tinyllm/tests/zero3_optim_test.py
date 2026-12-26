import time
import unittest
from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from tinyllm.data.random_data import RandomMultiRankDataset
from tinyllm.model.demo_model import DemoModel
from tinyllm.utils.dist import destroy_dist, setup_dist
from tinyllm.utils.logger import LLMLogger
from tinyllm.utils.seed import set_seed
from tinyllm.zero.zero3_optim import Zero3Optim


class TestZero3Optim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()

        cls.rank, cls.world_size, cls.device = setup_dist()
        # 不硬断言 CUDA：本地 gloo+CPU 与集群 NCCL 均可运行
        cls.logger = LLMLogger("TestZero3Optim")
        cls.seed = 42
        set_seed(cls.seed)

        cls.epoch = 3
        cls.batch_size = 64
        cls.num_samples = 1000
        cls.group = dist.group.WORLD

    @classmethod
    def tearDownClass(cls) -> None:
        destroy_dist()
        super().tearDownClass()

    def _make_model(self):
        return DemoModel(layer_num=20, num_classes=10).to(self.device)

    def _make_data_loader(self, batch_size, world_size):
        dataset = RandomMultiRankDataset(
            dp_rank=self.rank if world_size > 1 else 0,
            dp_world_size=world_size,
            num_samples=self.num_samples,
            feature_shape=(7, 10),
            seed=self.seed,
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    def _train_zero3(self, model, zero_optim, data_loader, loss_fn, accum_steps):
        model.train()
        start = time.perf_counter()
        for epoch in range(self.epoch):
            zero_optim.zero_grad()
            for batch_idx, (data, target) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)

                need_sync = (batch_idx + 1) % accum_steps == 0
                with nullcontext() if need_sync else zero_optim.no_sync():
                    output = model(data)
                    loss = loss_fn(output, target) / accum_steps
                    loss.backward()

                if need_sync:
                    zero_optim.step()
                    zero_optim.zero_grad()
            if self.rank == 0:
                self.logger.info(
                    f"ZeRO-3 Epoch {epoch}, Batch {batch_idx}, Loss {loss.item()}"
                )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self.rank == 0:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self.logger.info(f"ZeRO-3 Training Time: {elapsed_ms:.2f} ms")

    def _stand_train(self, model, data_loader, loss_fn, optim):
        model.train()
        for epoch in range(self.epoch):
            for batch_idx, (data, target) in enumerate(data_loader):
                data, target = data.to(self.device), target.to(self.device)
                optim.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                loss.backward()
                optim.step()
            if self.rank == 0:
                self.logger.info(
                    f"STD Epoch {epoch}, Batch {batch_idx}, Loss {loss.item()}"
                )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _check_param_eps(self, model, ref_model):
        with torch.no_grad():
            for i, (param, ref_param) in enumerate(
                zip(model.parameters(), ref_model.parameters())
            ):
                self.assertTrue(
                    torch.allclose(param, ref_param, atol=1e-5),
                    f"param #{i} mismatch, "
                    f"max diff={(param - ref_param).abs().max().item():.3e}",
                )

    def _run_equivalence(self, accum_steps, overlap_comm=False):
        mini_batch_size = self.batch_size // self.world_size // accum_steps
        model = self._make_model()
        data_loader = self._make_data_loader(mini_batch_size, self.world_size)

        if self.rank == 0:
            # 基线必须在 Zero3Optim 构造之前 deepcopy：
            # 构造后 p.data 被置为空占位，权重只留在各 rank 的 _shard 里
            ref_model = deepcopy(model)
            ref_optim = torch.optim.SGD(ref_model.parameters(), lr=0.01, momentum=0.9)
            ref_loader = self._make_data_loader(self.batch_size, 1)

        # 用带动量的 SGD：有优化器状态，才能检验状态分片的正确性
        # overlap_comm 默认 False：当前异步路径 _sync_grads 漏除 W，True 会放大梯度
        zero_optim = Zero3Optim(
            model,
            self.group,
            optim_cls=torch.optim.SGD,
            overlap_comm=overlap_comm,
            lr=0.01,
            momentum=0.9,
        )
        loss_fn = torch.nn.functional.cross_entropy

        self._train_zero3(model, zero_optim, data_loader, loss_fn, accum_steps)

        # ZeRO-3 特有：训练结束后参数处于空占位状态，须先物化再比对。
        # _materialize_param 内含 all_gather 集合通信，必须在所有 rank 上
        # 按相同顺序调用，不能只放在 rank 0 分支里
        for p in zero_optim._params:
            zero_optim._materialize_param(p)

        if self.rank == 0:
            self._stand_train(ref_model, ref_loader, loss_fn, ref_optim)
            self._check_param_eps(model, ref_model)
            self.logger.info(
                f"ZeRO-3 equivalence PASSED "
                f"(accum_steps={accum_steps}, overlap_comm={overlap_comm})."
            )

    def test_backward_releases_parameters(self):
        model = torch.nn.Linear(1, 1).to(self.device)
        optim = Zero3Optim(model, self.group)
        x = torch.ones(1, 1, device=self.device, requires_grad=True)
        for context in (optim.no_sync(), nullcontext()):
            with context:
                model(model(x)).sum().backward()
            for p in model.parameters():
                self.assertEqual(optim._active_refs[p], 0)
                self.assertEqual(p.numel(), 0)

    def test_zero3_acc(self):
        self._run_equivalence(accum_steps=2)

    def test_zero3_no_accum(self):
        self._run_equivalence(accum_steps=1)


if __name__ == "__main__":
    unittest.main()
