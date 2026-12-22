import unittest

import torch
import torch.distributed as dist

from tinyllm.utils.dist import destroy_dist, setup_dist
from tinyllm.utils.logger import LLMLogger


class TestAllGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rank, cls.world_size, cls.device = setup_dist()
        cls.logger = LLMLogger("all_gather_test")

    @classmethod
    def tearDownClass(cls) -> None:
        destroy_dist()
        return super().tearDownClass()

    def test_basic(self):
        chunk_size = 3
        input_t = torch.arange(
            self.rank * chunk_size,
            (self.rank + 1) * chunk_size,
            device=self.device,
            dtype=torch.float32,
        )

        output_t = torch.empty(
            chunk_size * self.world_size, device=self.device, dtype=torch.float32
        )

        dist.all_gather_into_tensor(output_t, input_t)

        expected = torch.arange(
            0, chunk_size * self.world_size, device=self.device, dtype=torch.float32
        )
        assert torch.equal(output_t, expected), (
            f"[Rank {self.rank}] 1D mismatch: got {output_t.tolist()}, expected {expected.tolist()}"
        )

        if self.rank == 0:
            self.logger.info(f"[PASS] All Gather basic tests passed!")

    def test_async_op(self):
        n = 16
        input_t = torch.full(
            (n,), float(self.rank + 10), device=self.device, dtype=torch.float32
        )
        output_t = torch.zeros(
            (n * self.world_size,), device=self.device, dtype=torch.float32
        )

        work = dist.all_gather_into_tensor(output_t, input_t, async_op=True)
        # 模拟通信期间的独立计算
        tmp = torch.randn(64, 64, device=self.device)
        _ = tmp @ tmp

        work.wait()

        for r in range(self.world_size):
            seg = output_t[r * n : (r + 1) * n]
            assert torch.all(seg == float(r + 10)), (
                f"[Rank {self.rank}] async segment {r} mismatch"
            )

        if self.rank == 0:
            self.logger.info(f"[PASS] All Gather + Overlap")
