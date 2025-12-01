# overlap/overlapped_attention.py
import torch
import torch.nn as nn
from typing import Optional
import logging
from overlap.async_comm import AsyncCommManager
from overlap.chunked_linear import ChunkedParallelLinear

logger = logging.getLogger(__name__)

class OverlappedFullAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        comm_group=None,
        layer_id: int = 0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.layer_id = layer_id
        
        # 确保 head_dim 是整数且正确计算
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
            
        self.head_dim = hidden_size // num_heads
        self.tp_size = torch.distributed.get_world_size(comm_group) if comm_group else 1

        # 确保可以整除
        if num_heads % self.tp_size != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by tp_size ({self.tp_size})")
        if num_kv_heads % self.tp_size != 0:
            raise ValueError(f"num_kv_heads ({num_kv_heads}) must be divisible by tp_size ({self.tp_size})")

        self.local_heads = num_heads // self.tp_size
        self.local_kv_heads = num_kv_heads // self.tp_size

        try:
            # Q/K/V projections
            self.q_proj = ChunkedParallelLinear(
                hidden_size,
                self.local_heads * self.head_dim,
                num_heads * self.head_dim,
                bias=True,
                is_q_proj=True,
                comm_group=comm_group,
                name=f"layer{layer_id}_q_proj",
            )
            self.k_proj = ChunkedParallelLinear(
                hidden_size,
                self.local_kv_heads * self.head_dim,
                num_kv_heads * self.head_dim,
                bias=True,
                is_q_proj=False,
                comm_group=comm_group,
                name=f"layer{layer_id}_k_proj",
            )
            self.v_proj = ChunkedParallelLinear(
                hidden_size,
                self.local_kv_heads * self.head_dim,
                num_kv_heads * self.head_dim,
                bias=True,
                is_q_proj=False,
                comm_group=comm_group,
                name=f"layer{layer_id}_v_proj",
            )
            self.o_proj = ChunkedParallelLinear(
                hidden_size,
                self.local_heads * self.head_dim,
                hidden_size,
                bias=False,
                is_q_proj=False,
                comm_group=comm_group,
                name=f"layer{layer_id}_o_proj",
            )

            self.comm_group = comm_group
            
        except Exception as e:
            logger.error(f"Failed to create attention layer {layer_id}: {e}")
            raise

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_prefill: bool = True,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # 创建通信管理器
        comm_manager = AsyncCommManager(self.comm_group)

        try:
            # Step 1: Compute Q (快速计算，无需通信)
            q = self.q_proj(hidden_states, is_prefill=is_prefill)  # [B, S, local_H * D]

            # Step 2: 启动K/V的异步通信
            k_future = self.k_proj(hidden_states, comm_manager, is_prefill)
            v_future = self.v_proj(hidden_states, comm_manager, is_prefill)

            # Step 3: 在等待通信的同时处理Q (计算通信重叠)
            # 确保 head_dim 是数值而不是张量
            head_dim_val = self.head_dim
            
            q = q.view(batch_size, seq_len, self.local_heads, head_dim_val).transpose(1, 2)

            # Step 4: 等待K/V通信完成
            k_full = k_future.wait() if hasattr(k_future, 'wait') else k_future
            v_full = v_future.wait() if hasattr(v_future, 'wait') else v_future

            # Step 5: 重塑K/V张量
            k = k_full.view(batch_size, seq_len, self.num_kv_heads, head_dim_val).transpose(1, 2)
            v = v_full.view(batch_size, seq_len, self.num_kv_heads, head_dim_val).transpose(1, 2)

            # Step 6: 注意力计算
            # 使用重复KV头来匹配Q头数量（如果是MQA/GQA）
            if self.num_kv_heads != self.num_heads:
                # 重复KV头以匹配Q头数量
                repeat_factor = self.num_heads // self.num_kv_heads
                k = k.repeat_interleave(repeat_factor, dim=1)
                v = v.repeat_interleave(repeat_factor, dim=1)

            # 注意：确保缩放因子是浮点数
            scale_factor = float(head_dim_val) ** -0.5
            attn_weights = torch.matmul(q, k.transpose(-1, -2)) * scale_factor
            
            # 应用注意力掩码
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask

            attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_output = torch.matmul(attn_weights, v)  # [B, local_H, S, D]

            # Step 7: 输出投影
            attn_output = attn_output.transpose(1, 2).contiguous().view(
                batch_size, seq_len, self.local_heads * head_dim_val
            )
            output = self.o_proj(attn_output, is_prefill=is_prefill)

            # Step 8: All-reduce输出（如果需要）
            if self.tp_size > 1:
                torch.distributed.all_reduce(output, group=self.comm_group)

            return output
            
        finally:
            # 确保清理所有未完成的通信操作
            comm_manager.wait_all()