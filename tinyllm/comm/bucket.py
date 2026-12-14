from dataclasses import dataclass
from typing import List

import torch
import torch.distributed as dist


class Bucket:
    def __init__(
        self,
        params: List[torch.nn.Parameter],
        gradient: torch.Tensor,
        group: torch.distributed.ProcessGroup = None,
    ):
        # 这里的梯度、参数不是单个，而是一组，一个 layer 或多个 layer
        self._gradient = gradient
        self._params = params
        self._group = group
        self._is_ok_param = set()
        self._world_size = dist.get_world_size(group=self._group)
        self._rank = dist.get_rank(group=self._group)
        self._handle = None

    def reset(self):
        self._is_ok_param.clear()
        self._gradient.zero_()
        self._handle = None

    def sync_gradient(self):
        self._handle = dist.all_reduce(
            self._gradient,
            op=dist.ReduceOp.AVG,
            group=self._group,
            async_op=True,
        )

    def wait(self):
        if self._handle is not None:
            self._handle.wait()

    def mark_param_ok(self, param: torch.nn.Parameter):
        assert id(param) not in self._is_ok_param, "Param is already marked as ok"
        self._is_ok_param.add(id(param))
        if len(self._is_ok_param) == len(self._params):
            self.sync_gradient()


@dataclass
class BucketInfo:
    start: int
    end: int
    idx: int


class BucketManager:
    def __init__(
        self,
        params: List[torch.nn.Parameter],
        group: torch.distributed.ProcessGroup = None,
        bucket_size: int = 25 * 1024 * 1024,  # 25MB
        grad_dtype: torch.dtype = torch.float32,
    ):
        self._buckets = []  # 存放桶的集合
        self._params = params
        self._group = group
        self._param_to_bucket = {}  # 存放参数到桶的映射
        self.grad_buffer = []  # 存放一组梯度数据
        self._bucket_size = bucket_size
        self._grad_dtype = grad_dtype
        self._next_bucket_to_sync = 0

        self._create_buckets()

    def _update_bucket_size(self, data, key, value):
        if key not in data:
            data[key] = value
        else:
            data[key] += value

    def _update_bucket_params(self, data, key, value):
        if key not in data:
            data[key] = []
        data[key].append(value)

    def _create_buckets(self):
        bucket_size = 0
        bucket_idx = 0
        max_buckets = {}
        buckets_to_params = {}

        for param in self._params:
            if not param.requires_grad:
                continue

            # 放到新桶
            if (
                bucket_size + param.numel() > self._bucket_size
                and bucket_idx in buckets_to_params
            ):
                # 更新桶到参数的映射
                bucket_idx += 1
                bucket_size = param.numel()

                self._param_to_bucket[param] = BucketInfo(
                    start=0,
                    end=bucket_size,
                    idx=bucket_idx,
                )

                # 因为是按桶通信的，为桶内所有 tensor 创建一块 buffer，所以需要更新最大桶大小
                self._update_bucket_size(max_buckets, bucket_idx, param.numel())
                self._update_bucket_params(buckets_to_params, bucket_idx, param)
            else:
                self._param_to_bucket[param] = BucketInfo(
                    start=bucket_size,
                    end=bucket_size + param.numel(),
                    idx=bucket_idx,
                )

                self._update_bucket_size(max_buckets, bucket_idx, param.numel())
                self._update_bucket_params(buckets_to_params, bucket_idx, param)

                bucket_size += param.numel()

        # 为每个桶分配梯度数据
        for i in sorted(max_buckets):
            self.grad_buffer.append(
                torch.zeros(
                    max_buckets[i],
                    dtype=self._grad_dtype,
                    device=torch.device("cuda"),
                )
            )
            self._buckets.append(
                Bucket(buckets_to_params[i], self.grad_buffer[i], self._group)
            )

        # 从 buffer 中取出 param 的区间，并 view 成固定 shape，关联到新建的 main_grad 属性
        for param in self._params:
            if param.requires_grad:
                info: BucketInfo = self._param_to_bucket[param]
                param.main_grad = self._get_view_from_tensor(
                    self.grad_buffer[info.idx], param.shape, info.start, info.end
                )

    def _get_view_from_tensor(self, tensor, shape, start, end):
        return tensor.narrow(0, start, end - start).view(*shape)

    def reset(self):
        for bucket in self._buckets:
            bucket.reset()

    def wait(self):
        for bucket in self._buckets:
            bucket.wait()

    def mark_param_ok(self, param: torch.nn.Parameter):
        idx = self._param_to_bucket[param].idx
        self._buckets[idx].mark_param_ok(param)
