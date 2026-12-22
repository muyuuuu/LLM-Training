import unittest

import torch
import torch.distributed as dist

from tinyllm.utils.dist import destroy_dist, setup_dist
from tinyllm.utils.logger import LLMLogger


class TestReduceScatter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.rank, cls.world_size, cls.device = setup_dist()
        cls.logger = LLMLogger("all_reduce_test")

    @classmethod
    def tearDownClass(cls) -> None:
        destroy_dist()
        super().tearDownClass()

    def test_basic_reduce(self):
        tensor = torch.arange(0, self.world_size, device=self.device)

        for dst in range(self.world_size):
            tensor_ = tensor.clone()
            dist.reduce(tensor_, dst=dst, op=dist.ReduceOp.SUM, async_op=False)

            if self.rank == dst:
                assert tensor_[dst] == self.world_size * dst

    def test_basic_reduce_scatter(self):
        input_tensor = torch.arange(
            0, self.world_size, device=self.device, dtype=torch.float32
        )
        output_shard = torch.empty((1,), dtype=torch.float32, device=self.device)

        dist.reduce_scatter_single(output_shard, input_tensor, op=dist.ReduceOp.SUM)

        expected = torch.tensor(
            self.rank * self.world_size, dtype=torch.float32, device=self.device
        )
        self.assertTrue(torch.allclose(output_shard, expected))
