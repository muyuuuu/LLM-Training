import torch
import torch.distributed as dist
import torch.nn as nn

from tinyllm.utils.logger import LLMLogger
import contextlib

class Zero2Optim:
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
        self._logger = LLMLogger("Zero2Optim")
        self._world_size = dist.get_world_size(group=group)
        self._rank = dist.get_rank(group=group)
        self._overlap_comm = overlap_comm
        self._require_grad_sync = True

        self._broadcast_parameters()

        self._params = [p for p in model.parameters() if p.requires_grad]

        self._numel = sum(p.numel() for p in self._params)
        self._shard_size = (self._numel + self._world_size - 1) // self._world_size
        self._padded_numel = self._shard_size * self._world_size

        self._shard_start = self._rank * self._shard_size
        self._shard_end = self._shard_start + self._shard_size

        device = self._params[0].device
        dtype = self._params[0].dtype

        # 全量参数 buffer（前向/反向视图，以及 step 后 all_gather 拼回最新参数）
        self._zero_param = torch.zeros(self._padded_numel, device=device, dtype=dtype)

        # ZeRO-2 核心：每个 rank 只常驻自己负责分片的梯度（不再分配全量 _zero_grad）
        self._shard_grad = torch.zeros(self._shard_size, device=device, dtype=dtype)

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

        # 本 rank 负责的参数分片（独立内存，避免 all_gather 输入/输出重叠）
        self._shard = nn.Parameter(
            self._zero_param.narrow(0, self._shard_start, self._shard_size).clone()
        )
        self._optim = optim_cls([self._shard], **optim_kwargs)

        # (work, dst_offset_in_shard, seg_len, recv_or_send_buf)
        self._owner_pending: list[tuple[dist.Work, int, int, torch.Tensor]] = []
        self._non_owner_pending: list[tuple[dist.Work, torch.Tensor]] = []
        self._hook_handles = []

        if self._world_size > 1:
            self._register_hooks()

        if self._rank == 0:
            self._logger.info(
                f"ZeRO-2 (no bucket): {self._numel} params, "
                f"shard_size={self._shard_size}/rank (padded={self._padded_numel}), "
                f"overlap_comm={self._overlap_comm}"
            )

    def _broadcast_parameters(self):
        with torch.no_grad():
            for p in self._model.parameters():
                dist.broadcast(p.data, src=0, group=self._group)

    def _make_grad_hook(self, param: nn.Parameter, start: int, end: int):
        def hook(_p: nn.Parameter):
            if _p.grad is None:
                return

            if not self._require_grad_sync:
                return

            grad_flat = _p.grad.detach().reshape(-1)
            # 释放单个参数上的梯度张量，避免额外驻留
            _p.grad = None

            # start, end 是参数在全量 _zero_param 中的起止位置
            # shard_size 是每个 rank 负责的参数分片大小
            # grad_flat 是刚算出来的梯度，长度是 end - start
            # _shard_grad 是本 rank 负责的参数分片的梯度累加结果

            cur = start
            while cur < end:
                # 算当前 param 的梯度的起点属于哪个 rank
                owner = cur // self._shard_size

                # 算当前 param 的梯度的终点，是否超过了 _shard_size
                # 如果超过了，就在当前 rank 的梯度中，就到 _shard_size 为止
                # 而后 cur = seg_end，去下一个 rank 处理超过的梯度

                # 如果没超过，在当前 rank 的梯度中，就到 end 为止

                owner_end = (owner + 1) * self._shard_size
                seg_end = min(end, owner_end)

                # 要处理的梯度长度
                seg_len = seg_end - cur

                # 当前 param 的梯度在 grad_flat 中的起始位置
                # 如果梯度终点超过了 _shard_size，下次循环时，只处理 grad_flat 中剩余的部分
                local_off = cur - start

                seg_grad = grad_flat.narrow(0, local_off, seg_len).contiguous()

                # owner 负责接受当前 param 的梯度
                work = dist.reduce(
                    seg_grad,
                    dst=owner,
                    op=dist.ReduceOp.AVG,
                    group=self._group,
                    async_op=self._overlap_comm,
                )

                if owner == self._rank:
                    dst_off = cur - self._shard_start
                    if self._overlap_comm and work is not None:
                        self._owner_pending.append((work, dst_off, seg_len, seg_grad))
                    else:
                        self._shard_grad.narrow(0, dst_off, seg_len).add_(seg_grad)
                else:
                    if self._overlap_comm and work is not None:
                        self._non_owner_pending.append((work, seg_grad))

                cur = seg_end

        return hook

    def _register_hooks(self):
        for p, (start, end) in self._param_slices.items():
            handle = p.register_post_accumulate_grad_hook(
                self._make_grad_hook(p, start, end)
            )
            self._hook_handles.append(handle)

    def _sync_grads(self):
        """等待所有异步 reduce 完成，并将本 rank 负责的梯度分片累加进 _shard_grad。"""
        for work, dst_off, seg_len, seg_grad in self._owner_pending:
            work.wait()
            self._shard_grad.narrow(0, dst_off, seg_len).add_(seg_grad)
        self._owner_pending.clear()

        for work, _seg_grad in self._non_owner_pending:
            work.wait()
        self._non_owner_pending.clear()

    def step(self):
        self._sync_grads()

        # 1. 仅用本 rank 的梯度分片更新本 rank 的参数分片
        self._shard.grad = self._shard_grad
        self._optim.step()

        # 2. 将各 rank 更新后的参数分片同步回全量 _zero_param
        with torch.no_grad():
            dist.all_gather_into_tensor(
                self._zero_param, self._shard.data, group=self._group
            )

    def zero_grad(self, set_to_none: bool = True):
        self._sync_grads()
        self._shard_grad.zero_()
        for p in self._params:
            p.grad = None
        self._optim.zero_grad(set_to_none=set_to_none)

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @contextlib.contextmanager
    def no_sync(self):
        previous = self._require_grad_sync
        self._require_grad_sync = False
        try:
            yield
        finally:
            self._require_grad_sync = previous
