# async_comm.py
import torch
import torch.distributed as dist
from typing import Optional, List, Any
import threading

class AsyncCommManager:
    def __init__(self, group: Optional[dist.ProcessGroup] = None):
        self.group = group or dist.GroupMember.WORLD
        self._futures = {}  # 使用字典管理future，便于追踪
        self._counter = 0   # 为每个操作分配唯一ID
        
    def all_gather_async(self, tensor: torch.Tensor, tag: Optional[str] = None) -> "FutureTensor":
        world_size = dist.get_world_size(self.group)
        if world_size == 1:
            return FutureTensor(tensor, is_dummy=True, tag=tag)

        output = torch.empty(
            tensor.shape[0], tensor.shape[1] * world_size,
            dtype=tensor.dtype, device=tensor.device
        )
        
        # 分块写入本地部分
        local_dim = tensor.shape[1]
        rank = dist.get_rank(self.group)
        output[:, rank * local_dim:(rank + 1) * local_dim].copy_(tensor)

        handle = dist.all_gather_into_tensor(
            output, tensor, group=self.group, async_op=True
        )
        
        future_id = self._counter
        self._counter += 1
        
        future = FutureTensor(output, handle=handle, tag=tag, manager=self, id=future_id)
        self._futures[future_id] = future
        return future

    def remove_future(self, future_id: int):
        """清理已完成的future"""
        if future_id in self._futures:
            del self._futures[future_id]

    def wait_all(self):
        """等待所有未完成的操作"""
        for future in list(self._futures.values()):
            future.wait()
        self._futures.clear()

    def get_pending_count(self) -> int:
        """获取待处理操作数量"""
        return len(self._futures)


class FutureTensor:
    def __init__(self, tensor: torch.Tensor, handle=None, is_dummy=False, 
                 tag: Optional[str] = None, manager: Optional[AsyncCommManager] = None, 
                 id: Optional[int] = None):
        self.tensor = tensor
        self.handle = handle
        self.is_dummy = is_dummy
        self.tag = tag
        self.manager = manager
        self.id = id
        self._completed = False

    def wait(self) -> torch.Tensor:
        if not self._completed and self.handle is not None and not self.is_dummy:
            self.handle.wait()
            self._completed = True
            
        # 清理已完成的future
        if self.manager and self.id is not None:
            self.manager.remove_future(self.id)
            
        return self.tensor

    def is_ready(self) -> bool:
        """检查操作是否已完成（非阻塞）"""
        if self._completed or self.is_dummy:
            return True
        if self.handle is None:
            return True
            
        # 检查NCCL操作状态
        try:
            # NCCL handle通常没有test方法，这里只是一个示例
            # 实际实现可能需要更复杂的机制
            return False
        except:
            return False

    def __getattr__(self, name):
        return getattr(self.tensor, name)