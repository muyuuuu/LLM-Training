import contextlib

import torch
import torch.distributed as dist
import torch.nn as nn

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
