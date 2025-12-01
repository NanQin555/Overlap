# chunked_linear.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Optional
from .async_comm import AsyncCommManager

class ChunkedParallelLinear(nn.Module):
    """
    改进版的分片并行线性层
    """
    def __init__(
        self,
        input_size: int,
        output_size_per_partition: int,
        total_output_size: int,
        bias: bool = True,
        is_q_proj: bool = False,
        comm_group: Optional[dist.ProcessGroup] = None,
        name: str = "",  # 添加名称便于调试
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size_per_partition = output_size_per_partition
        self.total_output_size = total_output_size
        self.is_q_proj = is_q_proj
        self.comm_group = comm_group
        self.name = name
        self.world_size = dist.get_world_size(comm_group) if comm_group else 1

        self.weight = nn.Parameter(torch.empty(output_size_per_partition, input_size))
        self.bias = nn.Parameter(torch.empty(output_size_per_partition)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=torch.sqrt(5.0))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / torch.sqrt(torch.tensor(fan_in))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        input_: torch.Tensor,
        comm_manager: Optional[AsyncCommManager] = None,
        is_prefill: bool = True,
    ):
        # Local compute
        local_out = F.linear(input_, self.weight, self.bias)

        # Q 不需要通信
        if self.is_q_proj:
            return local_out

        # 单卡情况直接返回
        if self.world_size <= 1:
            return local_out

        # Decode 阶段或没有通信管理器时使用同步通信
        if not is_prefill or comm_manager is None:
            gathered = torch.empty(
                local_out.shape[0], self.total_output_size,
                dtype=local_out.dtype, device=local_out.device
            )
            dist.all_gather_into_tensor(gathered, local_out, group=self.comm_group)
            return gathered

        # Prefill 阶段使用异步通信
        future = comm_manager.all_gather_async(local_out, tag=f"{self.name}_allgather")
        return future

    def extra_repr(self) -> str:
        return f'in_features={self.input_size}, out_features={self.total_output_size}, ' \
               f'partition_size={self.output_size_per_partition}, is_q_proj={self.is_q_proj}'