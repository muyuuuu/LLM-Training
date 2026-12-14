import contextlib
import time
import unittest
from copy import deepcopy

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from tinyllm.data.random_data import RandomMultiRankDataset
from tinyllm.engine.data_parallel import DataParallelWithBucket
from tinyllm.model.demo_model import DemoModel
from tinyllm.utils.dist import destroy_dist, setup_dist
from tinyllm.utils.logger import LLMLogger
from tinyllm.utils.seed import set_seed


class TestDataParallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()

        cls.rank, cls.world_size, cls.device = setup_dist()
        assert str(cls.device).startswith("cuda")
        cls.logger = LLMLogger("TestDataParallel")
        cls.seed = 42
        set_seed(cls.seed)

        cls.epoch = 3
        cls.batch_size = 64
        cls.num_samples = 1000
        cls.num_grad_sync_steps = 2
        cls.mini_batch_size = (
            cls.batch_size // cls.world_size // cls.num_grad_sync_steps
        )
        cls.group = dist.group.WORLD

    @classmethod
    def tearDownClass(cls) -> None:
        destroy_dist()
        super().tearDownClass()

    def _make_model(self):
        return DemoModel(layer_num=2000, num_classes=10).to(self.device)

    def _make_data_loader(self, batch_size, world_size):
        dataset = RandomMultiRankDataset(
            dp_rank=self.rank,
            dp_world_size=world_size,
            num_samples=1000,
            feature_shape=(7, 10),
            seed=self.seed,
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    def _train_dp_with_grad_accum(
        self, model: DataParallelWithBucket, data_loader, loss_fn, device, optim
    ):
        model.train()
        start = time.perf_counter()
        for epoch in range(self.epoch):
            model.zero_grad()
            for batch_idx, (data, target) in enumerate(data_loader):
                data, target = data.to(device), target.to(device)

                is_need_sync = (batch_idx + 1) % self.num_grad_sync_steps == 0

                # 需要同步时，调用空上下文，实现梯度通信，更新参数
                # 否则的话只累积梯度
                ctx = contextlib.nullcontext() if is_need_sync else model.no_sync()
                with ctx:
                    output = model(data)
                    loss = loss_fn(output, target) / self.num_grad_sync_steps
                    loss.backward()
                if is_need_sync:
                    model.wait()
                    optim.step()
                    model.zero_grad()
            if self.rank == 0:
                self.logger.info(
                    f"DP Bucket Epoch {epoch}, Batch {batch_idx}, Loss {loss.item()}"
                )
        torch.cuda.synchronize()
        end = time.perf_counter()
        if self.rank == 0:
            elapsed_ms = (end - start) * 1000
            self.logger.info(f"DP Bucket Training Time: {elapsed_ms:.2f} ms")

    def _stand_train(self, model, data_loader, loss_fn, device, optim):
        model.train()
        start = time.perf_counter()
        for epoch in range(self.epoch):
            for batch_idx, (data, target) in enumerate(data_loader):
                data, target = data.to(device), target.to(device)
                optim.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                loss.backward()
                optim.step()
            if self.rank == 0:
                self.logger.info(
                    f"STD Epoch {epoch}, Batch {batch_idx}, Loss {loss.item()}"
                )
        torch.cuda.synchronize()
        end = time.perf_counter()
        if self.rank == 0:
            elapsed_ms = (end - start) * 1000
            self.logger.info(f"STD Training Time: {elapsed_ms:.2f} ms")

    def _check_param_eps(self, model, ref_model):
        with torch.no_grad():
            for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                self.assertTrue(torch.allclose(param, ref_param, atol=1e-6))

    def test_data_parallel_acc(self):
        model = self._make_model()
        optim = torch.optim.SGD(model.parameters(), lr=0.01)
        data_loader = self._make_data_loader(self.mini_batch_size, self.world_size)

        if self.rank == 0:
            ref_model = deepcopy(model)
            ref_optim = torch.optim.SGD(ref_model.parameters(), lr=0.01)
            ref_loader = self._make_data_loader(self.batch_size, 1)

        dp = DataParallelWithBucket(module=model, process_group=self.group)
        loss_fn = torch.nn.functional.cross_entropy

        self._train_dp_with_grad_accum(dp, data_loader, loss_fn, self.device, optim)
        if self.rank == 0:
            self._stand_train(ref_model, ref_loader, loss_fn, self.device, ref_optim)
            self._check_param_eps(model, ref_model)
            self.logger.info("DataParallel with Bucket training PASSED.")
