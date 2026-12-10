import time
from contextlib import contextmanager

import torch

from .logger import LLMLogger


@contextmanager
def profile_step(device=None, print_log=True):
    """
    用于统计单步训练耗时和 GPU 显存占用的上下文管理器。

    参数:
        step_name (str): 步骤名称，用于日志打印
        device (torch.device or int): 需要监控的 GPU 卡，默认为当前设备
        print_log (bool): 退出时是否直接打印结果
    """
    # 检查是否有可用的 CUDA 设备
    use_cuda = torch.cuda.is_available()

    logger = LLMLogger("llm_profiler")

    # 存储统计结果的字典，供外部读取
    metrics = {
        "time_ms": 0.0,
        "max_allocated_mb": 0.0,
        "max_reserved_mb": 0.0,
    }

    if use_cuda:
        if device is None:
            device = torch.cuda.current_device()

        torch.cuda.reset_peak_memory_stats(device)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize(device)
        start_event.record()
    else:
        start_time = time.perf_counter()

    try:
        yield metrics
    finally:
        if use_cuda:
            end_event.record()
            torch.cuda.synchronize(device)

            elapsed_time_ms = start_event.elapsed_time(end_event)
            max_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            max_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)

            metrics["time_ms"] = elapsed_time_ms
            metrics["max_allocated_mb"] = max_allocated_mb
            metrics["max_reserved_mb"] = max_reserved_mb
        else:
            elapsed_time_ms = (time.perf_counter() - start_time) * 1000
            metrics["time_ms"] = elapsed_time_ms

        if print_log:
            if use_cuda:
                logger.info(
                    f"耗时: {metrics['time_ms']:.2f} ms | "
                    f"活跃显存峰值: {metrics['max_allocated_mb']:.2f} MB | "
                    f"显存池峰值: {metrics['max_reserved_mb']:.2f} MB"
                )
            else:
                logger.info(f"耗时 (CPU): {metrics['time_ms']:.2f} ms")
