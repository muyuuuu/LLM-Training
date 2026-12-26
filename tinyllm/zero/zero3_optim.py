from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn

from tinyllm.utils.logger import LLMLogger


class Zero3Optim:
    """原型级 ZeRO-3(参数分片 + 按需物化 + 定向 reduce 梯度分片)。

    - 平时不常驻全量参数 buffer, 仅保留本 rank 分片 _shard 与 _shard_grad(约 Ψ/W)
    - 前向/反向通过 hook 临时 all_gather 拼出完整参数并挂回 p.data，算完即释放
    - 反向梯度通过 hook 定向 reduce 到 owner, owner 以 1/W 累进 _shard_grad
    - 教学原型：默认单参数按需通信(无 bucket), 便于对照 ZeRO-2 理解生命周期
    """

    def __init__(
        self,
        model: nn.Module,
        group: dist.ProcessGroup,
        optim_cls=torch.optim.AdamW,
        overlap_comm: bool = False,
        **optim_kwargs,
    ):
        self._model = model
        self._group = group
        self._logger = LLMLogger("Zero3Optim")
        self._world_size = dist.get_world_size(group=group)
        self._rank = dist.get_rank(group=group)
        self._overlap_comm = overlap_comm
        self._require_grad_sync = True

        self._broadcast_params()

        self._params = [p for p in model.parameters() if p.requires_grad]
        if not self._params:
            raise ValueError("No trainable parameters found in model.")

        self._numel = sum(p.numel() for p in self._params)
        device = self._params[0].device
        dtype = self._params[0].dtype

        # 整参数所有权划分(与 Zero2Optim 一致, 避免单参数跨 rank 切分)
        self._owner: dict[nn.Parameter, int] = {}
        self._shard_numels = [0] * self._world_size
        self._param_slices: dict[nn.Parameter, tuple[int, int]] = {}
        self._param_shapes: dict[nn.Parameter, torch.Size] = {}

        offset = 0
        for p in self._params:
            n = p.numel()
            owner = min(offset * self._world_size // self._numel, self._world_size - 1)
            self._owner[p] = owner
            self._shard_numels[owner] += n
            self._param_slices[p] = (offset, offset + n)
            self._param_shapes[p] = p.shape
            offset += n

        self._shard_starts = [0] * self._world_size
        for r in range(1, self._world_size):
            self._shard_starts[r] = self._shard_starts[r - 1] + self._shard_numels[r - 1]

        # ZeRO-3 核心：只保留本 rank 的参数分片与梯度分片(不常驻全量 _zero_param)
        my_start = self._shard_starts[self._rank]
        my_numel = self._shard_numels[self._rank]
        self._shard_flat = torch.zeros(my_numel, device=device, dtype=dtype)

        with torch.no_grad():
            for p in self._params:
                start, end = self._param_slices[p]
                owner = self._owner[p]
                if owner == self._rank:
                    local_off = start - my_start
                    self._shard_flat.narrow(0, local_off, end - start).copy_(
                        p.data.detach().reshape(-1)
                    )
                # 释放原始独立参数存储, 后续前向/反向按需物化
                p.data = torch.empty(0, device=device, dtype=dtype)

        self._shard = nn.Parameter(self._shard_flat)
        self._shard_grad = torch.zeros(my_numel, device=device, dtype=dtype)
        self._optim = optim_cls([self._shard], **optim_kwargs)

        # 记录每个参数当前被多少个 forward/backward 活跃引用, 归零时释放物化权重
        self._active_refs: dict[nn.Parameter, int] = {p: 0 for p in self._params}
        self._pending_grads: list[tuple] = []
        self._hook_handles = []

        self._register_hooks()

        if self._rank == 0:
            self._logger.info(
                f"ZeRO-3 (prototype): {self._numel} params, "
                f"shard numels per rank {self._shard_numels}, "
                f"overlap_comm={self._overlap_comm}"
            )

    def _broadcast_params(self):
        if self._world_size <= 1:
            return
        with torch.no_grad():
            for p in self._model.parameters():
                dist.broadcast(p, src=0, group=self._group)

    @contextmanager
    def no_sync(self):
        previous = self._require_grad_sync
        self._require_grad_sync = False
        try:
            yield
        finally:
            self._require_grad_sync = previous

    def _param_shard_slice(self, p: nn.Parameter) -> torch.Tensor:
        start, end = self._param_slices[p]
        owner = self._owner[p]
        n = end - start
        if self._rank == owner:
            local_off = start - self._shard_starts[owner]
            return self._shard.data.narrow(0, local_off, n).contiguous()
        return torch.empty(n, device=self._shard.device, dtype=self._shard.dtype)

    def _materialize_param(self, p: nn.Parameter):
        """将单个参数从各 rank 分片 all_gather 拼回完整 shape 并挂到 p.data。"""
        start, end = self._param_slices[p]
        n = end - start

        shard_slice = self._param_shard_slice(p)
        gathered = [
            torch.empty(n, device=self._shard.device, dtype=self._shard.dtype)
            for _ in range(self._world_size)
        ]
        dist.all_gather(gathered, shard_slice, group=self._group)
        owner = self._owner[p]
        p.data = gathered[owner].view(self._param_shapes[p])

    def _release_param(self, p: nn.Parameter):
        """释放临时物化的全量参数, 恢复空占位。"""
        p.data = torch.empty(0, device=self._shard.device, dtype=self._shard.dtype)

    def _acquire(self, p: nn.Parameter):
        if self._active_refs[p] == 0:
            self._materialize_param(p)
        self._active_refs[p] += 1

    def _release(self, p: nn.Parameter):
        self._active_refs[p] -= 1
        if self._active_refs[p] <= 0:
            self._active_refs[p] = 0
            self._release_param(p)

    def _make_grad_hook(self, owner: int, start: int, end: int):
        n = end - start
        shard_offset = start - self._shard_starts[owner]

        def hook(_p: nn.Parameter):
            # 在参数梯度累加完成后，释放反向传播时物化的完整参数，回收显存。
            if self._active_refs[_p] > 0:
                self._release(_p)
            if _p.grad is None:
                return
            if not self._require_grad_sync:
                return

            grad_flat = _p.grad.detach().reshape(-1).contiguous()
            if self._world_size == 1:
                self._shard_grad.narrow(0, shard_offset, n).add_(grad_flat)
            elif self._overlap_comm:
                work = dist.reduce(
                    grad_flat,
                    dst=owner,
                    op=dist.ReduceOp.SUM,
                    group=self._group,
                    async_op=True,
                )
                self._pending_grads.append((work, owner, grad_flat, shard_offset, n))
            else:
                dist.reduce(
                    grad_flat, dst=owner, op=dist.ReduceOp.SUM, group=self._group
                )
                if self._rank == owner:
                    self._shard_grad.narrow(0, shard_offset, n).add_(
                        grad_flat, alpha=1.0 / self._world_size
                    )
            _p.grad = None

        return hook

    def _register_hooks(self):
        # 1. 模块级前向/反向 hook：按需物化与释放参数
        for module in self._model.modules():
            params = [p for p in module.parameters(recurse=False) if p.requires_grad]
            if not params:
                continue

            def pre_hook(_mod, _inp, ps=params):
                for p in ps:
                    self._acquire(p)

            def fwd_hook(_mod, _inp, _out, ps=params):
                for p in ps:
                    self._release(p)

            def bwd_pre_hook(_mod, _grad_out, ps=params):
                for p in ps:
                    # 共享参数在一次 backward 中可能触发多次模块级 pre_hook，
                    # 但只触发一次参数级 post_accumulate_grad_hook，因此只取得一次引用。
                    if self._active_refs[p] == 0:
                        self._acquire(p)

            self._hook_handles.append(module.register_forward_pre_hook(pre_hook))
            self._hook_handles.append(module.register_forward_hook(fwd_hook))
            self._hook_handles.append(
                module.register_full_backward_pre_hook(bwd_pre_hook)
            )

        # 2. 参数级梯度 hook：定向规约到 owner
        for p, (start, end) in self._param_slices.items():
            handle = p.register_post_accumulate_grad_hook(
                self._make_grad_hook(self._owner[p], start, end)
            )
            self._hook_handles.append(handle)

    def _sync_grads(self):
        for work, owner, grad_flat, shard_offset, n in self._pending_grads:
            work.wait()
            if self._rank == owner:
                self._shard_grad.narrow(0, shard_offset, n).add_(grad_flat)
        self._pending_grads.clear()

    def _release_unused_params(self):
        # 未参与计算的参数不会触发 post-accumulate hook，更新前须丢弃旧权重。
        for p, refs in self._active_refs.items():
            if refs > 0:
                self._release(p)

    def step(self):
        self._release_unused_params()
        self._sync_grads()
        self._shard.grad = self._shard_grad
        self._optim.step()

    def zero_grad(self, set_to_none: bool = True):
        self._release_unused_params()
        for work, *_ in self._pending_grads:
            work.wait()
        self._pending_grads.clear()

        self._shard_grad.zero_()
        for p in self._params:
            p.grad = None
        self._optim.zero_grad(set_to_none=set_to_none)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
