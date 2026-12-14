import contextlib

import torch
import torch.distributed as dist
import torch.nn as nn

from tinyllm.comm.bucket import BucketManager
from tinyllm.utils.logger import LLMLogger


class DataParallel(nn.Module):
    def __init__(self, module, process_group):
        super(DataParallel, self).__init__()
        self._module = module
        self._process_group = process_group
        self._world_size = dist.get_world_size(group=self._process_group)
        self._logger = LLMLogger("DataParallel")
        self._rank = dist.get_rank(group=self._process_group)

        # 初始化参数，保证参数起点一致
        self._init_broadcast_parameters()

        # 梯度注册
        self._register_gradients()

        self._require_backward_grad_sync = True

    def forward(self, *args, **kwargs):
        return self._module(*args, **kwargs)

    def _init_broadcast_parameters(self):
        with torch.no_grad():
            for param in self._module.parameters():
                dist.broadcast(param, src=0, group=self._process_group)
        if self._rank == 0:
            self._logger.info(
                f"Broadcasting parameters from rank 0 to {self._world_size} ranks"
            )

    def _allreduce_hook(self):
        def hook(param):
            if not self._require_backward_grad_sync:
                return
            if param.grad is None:
                return

            # 仅在梯度累积结束后同步
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=self._process_group)
            param.grad.div_(self._world_size)

        return hook

    def _register_gradients(self):
        for param in self._module.parameters():
            if param.requires_grad:
                # 完成梯度累加后回调
                param.register_post_accumulate_grad_hook(self._allreduce_hook())

    # 梯度累积阶段，不需要同步
    @contextlib.contextmanager
    def no_sync(self):
        self._require_backward_grad_sync = False
        try:
            yield
        finally:
            self._require_backward_grad_sync = True


class DataParallelWithBucket(torch.nn.Module):
    def __init__(
        self, module: torch.nn.Module, bucket_size: int = 25_000_000, process_group=None
    ):
        super().__init__()
        self._module = module
        self._bucket_size = bucket_size
        self._process_group = (
            process_group if process_group is not None else dist.group.WORLD
        )
        self._logger = LLMLogger("DataParallelWithBucket")
        self._world_size = dist.get_world_size(group=self._process_group)
        self._rank = dist.get_rank(group=self._process_group)

        self._init_broadcast_parameters()

        # 注意：反向传播先算最后一层，所以按逆序传给 _initialize_buckets，让先算完的层凑在前面的桶里
        self._params = [
            p for p in reversed(list(self._module.parameters())) if p.requires_grad
        ]

        self._bucket_manager = BucketManager(
            self._params, self._process_group, self._bucket_size
        )

        self._register_grad_hooks()
        self._require_backward_grad_sync = True

    def _init_broadcast_parameters(self):
        with torch.no_grad():
            for param in self._module.parameters():
                dist.broadcast(param, src=0, group=self._process_group)
        if self._rank == 0:
            self._logger.info(
                f"Broadcasting parameters from rank 0 to {self._world_size} ranks"
            )

    def _register_grad_hooks(self):
        for param in self._params:
            if not param.requires_grad:
                continue

            def _make_hook(p: torch.nn.Parameter):
                def hook(_):
                    # 1. 把 PyTorch 刚算出的 p.grad 拷贝/累加进连续 buffer 视图 p.main_grad
                    # （梯度累积场景下用 +=，非累积每轮 zero_grad 清零）
                    if p.grad is not None:
                        p.main_grad.add_(p.grad)
                        p.grad = None  # 释放零散的 p.grad 显存
                    # 2. 通知桶状态更新，凑齐整桶就触发异步通信
                    if self._require_backward_grad_sync:
                        self._bucket_manager.mark_param_ok(p)

                return hook

            # PyTorch 2.x 推荐：梯度累加到 .grad 后触发
            param.register_post_accumulate_grad_hook(_make_hook(param))

    def forward(self, *args, **kwargs):
        return self._module(*args, **kwargs)

    def zero_grad(self):
        self._bucket_manager.reset()
        for param in self._params:
            param.grad = None

    def wait(self):
        self._bucket_manager.wait()
        for param in self._params:
            param.grad = param.main_grad

    # 梯度累积阶段，不需要同步
    @contextlib.contextmanager
    def no_sync(self):
        self._require_backward_grad_sync = False
        try:
            yield
        finally:
            self._require_backward_grad_sync = True
