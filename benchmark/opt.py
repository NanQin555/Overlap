# optimized_inference.py
import torch
import time
from typing import Optional, Dict, Any
from overlap.wrapper import OverlapModelWrapper

class OptimizedInference:
    """使用优化库的推理实现"""
    
    def __init__(self, model: torch.nn.Module, device: torch.device, 
                 comm_group=None, enable_logging: bool = False):
        self.device = device
        # 使用优化库包装模型
        self.model = OverlapModelWrapper(model, comm_group=comm_group)
        self.model.to(device)
        self.model.eval()
        
    def prefill(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Prefill阶段推理（使用优化）"""
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
            
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True
            )
        end_time = time.time()
        
        return {
            "logits": outputs.logits,
            "past_key_values": outputs.past_key_values,
            "prefill_time": end_time - start_time,
            "seq_len": input_ids.shape[1]
        }
    
    def decode(self, input_ids: torch.Tensor, past_key_values: Any,
               attention_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Decode阶段推理（使用优化）"""
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
            
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )
        end_time = time.time()
        
        return {
            "logits": outputs.logits,
            "past_key_values": outputs.past_key_values,
            "decode_time": end_time - start_time
        }
    
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 10,
                 temperature: float = 1.0) -> Dict[str, Any]:
        """完整的文本生成流程（使用优化）"""
        # Prefill阶段
        prefill_result = self.prefill(input_ids)
        
        generated_tokens = []
        past_key_values = prefill_result["past_key_values"]
        current_input = input_ids
        
        decode_times = []
        
        # Decode阶段
        for i in range(max_new_tokens):
            # 获取下一个token
            next_token_logits = prefill_result["logits"][:, -1, :] / temperature
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Decode步骤
            decode_result = self.decode(next_token, past_key_values)
            
            generated_tokens.append(next_token.item())
            past_key_values = decode_result["past_key_values"]
            decode_times.append(decode_result["decode_time"])
            
            # 更新结果用于下一次迭代
            prefill_result["logits"] = decode_result["logits"]
        
        return {
            "generated_tokens": generated_tokens,
            "prefill_time": prefill_result["prefill_time"],
            "decode_times": decode_times,
            "total_decode_time": sum(decode_times),
            "avg_decode_time": sum(decode_times) / len(decode_times) if decode_times else 0
        }