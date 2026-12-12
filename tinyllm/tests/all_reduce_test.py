import unittest

import torch
import torch.distributed as dist

from tinyllm.utils.dist import destroy_dist, setup_dist
from tinyllm.utils.logger import LLMLogger


class TestAllReduce(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.rank, cls.world_size, cls.device = setup_dist()
        cls.logger = LLMLogger("all_reduce_test")

    @classmethod
    def tearDownClass(cls) -> None:
        destroy_dist()
        super().tearDownClass()

    def test_basic(self):
        tensor = torch.tensor([1.0, 2.0], device=self.device) * (self.rank + 1)

        t_sum = tensor.clone()
        dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
        expected_sum = torch.tensor([1.0, 2.0], device=self.device) * sum(
            range(1, self.world_size + 1)
        )
        assert torch.allclose(t_sum, expected_sum), f"SUM mismatch"

        t_max = tensor.clone()
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
        expected_max = torch.tensor([1.0, 2.0], device=self.device) * self.world_size
        assert torch.allclose(t_max, expected_max), f"MAX mismatch"

        t_mean = tensor.clone()
        dist.all_reduce(t_mean, op=dist.ReduceOp.SUM)
        t_mean.div_(self.world_size)
        assert torch.allclose(t_mean, expected_sum / self.world_size)

        if self.rank == 0:
            self.logger.info(f"[PASS] AllReduce basic tests [SUM, MAX, MEAN] passed!")

    def test_overlap(self):
        tensor = torch.tensor([1.0, 2.0], device=self.device) * (self.rank + 1)
        work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True)

        a = torch.randn(512, 256, device=self.device)
        b = torch.randn(256, 512, device=self.device)
        c = a @ b

        work.wait()

        if self.rank == 0:
            assert c.shape == (512, 512)
            self.logger.info(f"[PASS] AllReduce + Overlap")
