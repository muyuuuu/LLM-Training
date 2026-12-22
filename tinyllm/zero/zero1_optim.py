from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn

from tinyllm.utils.logger import LLMLogger


class Zero1Optim:
    def __init__(
        self,
        model: nn.Module,
        group: dist.ProcessGroup,
        optim_cls=torch.optim.AdamW,
        overlap_comm: bool = True,
        **optim_kwargs,
    ):
        self._model = model
        self._group = group
        self._logger = LLMLogger("Zero1Optim")
        self._world_size = dist.get_world_size(group=group)
        self._rank = dist.get_rank(group=group)
        self._overlap_comm = overlap_comm
        self._require_grad_sync = True

        self._broadcast_params()

        self._params = [p for p in model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("No trainable parameters found in model.")

        self._numel = sum(p.numel() for p in self._params)
        self._shard_size = (self._numel + self._world_size - 1) // self._world_size
        self._padded_numel = self._shard_size * self._world_size

        device = self._params[0].device
        dtype = self._params[0].dtype

        self._zero_param = torch.zeros(self._padded_numel, device=device, dtype=dtype)
        self._zero_grad = torch.zeros_like(self._zero_param)
        self._param_slices: dict[nn.Parameter, tuple[int, int]] = {}

        offset = 0
        with torch.no_grad():
            for p in self._params:
                n = p.numel()
                view = self._zero_param.narrow(0, offset, n).view(p.shape)
                view.copy_(p.data)
                p.data = view
                self._param_slices[p] = (offset, offset + n)
                offset += n

        start = self._rank * self._shard_size
        self._shard = nn.Parameter(
            self._zero_param.narrow(0, start, self._shard_size).clone()
        )
        self._shard_grad = self._zero_grad.narrow(0, start, self._shard_size)

        self._optim = optim_cls([self._shard], **optim_kwargs)

        self._works: list[dist.Work] = []
        self._hook_handles = []
        if self._world_size > 1:
            self._register_hooks()

        if self._rank == 0:
            self._logger.info(
                f"ZeRO-1: {self._numel} params, "
                f"shard {self._shard_size}/rank (padded to {self._padded_numel}), "
                f"overlap_comm={self._overlap_comm}"
            )

    def _broadcast_params(self):
        """在训练开始前，将全量参数广播到所有 rank。"""
        if self._world_size <= 1:
            return

        with torch.no_grad():
            for p in self._model.parameters():
                dist.broadcast(p, src=0, group=self._group)

    @contextmanager
    def no_sync(self):
        """只累积本地梯度，留到最后一次 backward 再规约。"""
        previous = self._require_grad_sync
        self._require_grad_sync = False
        try:
            yield
        finally:
            self._require_grad_sync = previous

    def _make_grad_hook(self, start: int, end: int):
        dst_slice = self._zero_grad.narrow(0, start, end - start)

        def hook(_p: nn.Parameter):
            if _p.grad is None:
                return

            grad_flat = _p.grad.detach().reshape(-1)
            # 将本次 backward 产生的梯度累加进扁平 grad buffer
            dst_slice.add_(grad_flat)
            # 释放分散在各参数上的梯度，减少显存占用
            _p.grad = None

            if not self._require_grad_sync:
                return

            work = dist.all_reduce(
                dst_slice,
                op=dist.ReduceOp.AVG,
                group=self._group,
                async_op=self._overlap_comm,
            )
            if work is not None:
                self._works.append(work)

        return hook

    def _register_hooks(self):
        for p, (start, end) in self._param_slices.items():
            handle = p.register_post_accumulate_grad_hook(
                self._make_grad_hook(start, end)
            )
            self._hook_handles.append(handle)

    def _sync_grads(self):
        """等待所有异步规约完成，并计算全局平均梯度。"""
        if self._world_size <= 1:
            return

        for w in self._works:
            w.wait()
        self._works.clear()

    def step(self):
        # 1. 确保所有梯度都已完成规约与全局平均
        self._sync_grads()

        # 2. 只更新本 rank 负责的参数分片
        self._shard.grad = self._shard_grad
        self._optim.step()

        # 3. 将各 rank 更新后的分片拼回全量参数 buffer
        if self._world_size > 1:
            with torch.no_grad():
                dist.all_gather_into_tensor(
                    self._zero_param, self._shard.data, group=self._group
                )

    def zero_grad(self, set_to_none: bool = True):
        # 若上一步未走 step() 就直接清零，先排空残留的异步句柄避免异常
        for w in self._works:
            w.wait()
        self._works.clear()

        self._zero_grad.zero_()
        for p in self._params:
            p.grad = None if set_to_none else torch.zeros_like(p)
        self._optim.zero_grad(set_to_none=set_to_none)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
