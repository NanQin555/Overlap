# overlap/wrapper.py
import torch
import torch.nn as nn
from typing import Any
import logging
from .logger import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

class OverlapModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, comm_group=None, enable_logging: bool = False):
        super().__init__()
        self.model = model
            
        # 替换所有注意力层
        self.replace_attention_layers(self.model, comm_group)
        self._is_compiled = False

    def forward(self, *args, **kwargs):
        # 自动判断 prefill vs decode
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is not None:
            is_prefill = input_ids.shape[1] > 1
            kwargs["is_prefill"] = is_prefill
        return self.model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def replace_attention_layers(self, model: nn.Module, comm_group=None, layer_counter=None):
        """递归替换所有 Attention 层为 Overlapped 版本"""
        if layer_counter is None:
            layer_counter = [0]
            
        for name, module in model.named_children():
            # 棭测 Qwen2 注意力层
            logger.debug(f"Module name: {name}, type: {type(module).__module__}.{type(module).__name__}")
            if self._is_qwen2_attention(module):
                logger.info(f"Replacing Qwen2 attention layer: {name}")
                try:
                    new_attn = self._create_overlapped_attention_for_qwen2(module, comm_group, layer_counter[0])
                    setattr(model, name, new_attn)
                    layer_counter[0] += 1
                    logger.info(f"Successfully replaced Qwen2 attention layer {name}")
                except Exception as e:
                    logger.warning(f"Failed to replace Qwen2 attention layer {name}: {e}")
            # 检测其他类型的注意力层
            elif self._is_generic_attention(module):
                logger.info(f"Replacing generic attention layer: {name}")
                try:
                    new_attn = self._create_overlapped_attention_generic(module, comm_group, layer_counter[0])
                    setattr(model, name, new_attn)
                    layer_counter[0] += 1
                    logger.info(f"Successfully replaced generic attention layer {name}")
                except Exception as e:
                    logger.warning(f"Failed to replace generic attention layer {name}: {e}")
            else:
                # 递归处理子模块
                self.replace_attention_layers(module, comm_group, layer_counter)
    
    def _is_qwen2_attention(self, module: nn.Module) -> bool:
        cls_name = module.__class__.__name__
        if "Qwen2Attention" in cls_name:
            return True
        # 保留原有属性检查作为 fallback
        required_attrs = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        has_proj = all(hasattr(module, attr) for attr in required_attrs)
        has_meta = hasattr(module, 'num_heads') and hasattr(module, 'hidden_size')
        return has_proj and has_meta
    
    def _is_generic_attention(self, module):
        """仅匹配无法被 Qwen2 等专用规则捕获的、结构清晰的通用 Attention"""
        class_name = module.__class__.__name__

        # 可以添加其他已知的 Attention 类型，如 LlamaAttention、MistralAttention 等
        known_attention_classes = {
            "LlamaAttention",
            "MistralAttention",
            "GemmaAttention",
            "Phi3Attention",
            # 注意：不要包含 DecoderLayer、ModuleList、MLP 等！
        }
        return class_name in known_attention_classes
    
def _create_overlapped_attention_for_qwen2(self, old_module: nn.Module, comm_group, layer_id: int):
    """为 Qwen2 注意力层创建重叠版本"""
    from overlap.overlapped_attention import OverlappedFullAttention
    
    # === 提取 hidden_size ===
    hidden_size = None
    if hasattr(old_module, 'hidden_size'):
        hidden_size = old_module.hidden_size
    elif hasattr(old_module, 'q_proj') and hasattr(old_module.q_proj, 'in_features'):
        hidden_size = old_module.q_proj.in_features
    else:
        raise ValueError(
            f"Cannot determine hidden_size for Qwen2Attention layer {layer_id}. "
            f"Module has attrs: {list(old_module.__dict__.keys())}"
        )

    # === 提取 num_heads (必须存在) ===
    if not hasattr(old_module, 'num_heads'):
        raise ValueError(f"Qwen2Attention layer {layer_id} missing 'num_heads' attribute.")
    num_heads = old_module.num_heads

    # === 提取 num_key_value_heads (Qwen2 支持 GQA) ===
    if hasattr(old_module, 'num_key_value_heads'):
        num_key_value_heads = old_module.num_key_value_heads
    else:
        # 如果没有显式 KV heads，则等于 num_heads（即 MHA）
        num_key_value_heads = num_heads

    # === 日志 ===
    logger.info(
        f"Creating overlapped attn for layer {layer_id}: "
        f"hidden_size={hidden_size}, num_heads={num_heads}, "
        f"num_kv_heads={num_key_value_heads}"
    )
    
    # === 创建新 Attention ===
    new_attn = OverlappedFullAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_key_value_heads,
        comm_group=comm_group,
        layer_id=layer_id,
    )
    
    # === 复制权重 ===
    self._copy_qwen2_attention_weights(old_module, new_attn)
    
    return new_attn
    
    def _create_overlapped_attention_generic(self, old_module: nn.Module, comm_group, layer_id: int):
        """为通用注意力层创建重叠版本"""
        from overlap.overlapped_attention import OverlappedFullAttention
        
        hidden_size = getattr(old_module, 'hidden_size', None)
        if hidden_size is None and hasattr(old_module, 'embed_dim'):
            hidden_size = old_module.embed_dim
        
        num_heads = getattr(old_module, 'num_heads', None)
        num_kv_heads = getattr(old_module, 'num_kv_heads', num_heads)
        
        if hidden_size is None or num_kv_heads is None:
            raise ValueError(f"Cannot determine hidden_size for layer {layer_id}")
        
        new_attn = OverlappedFullAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            comm_group=comm_group,
            layer_id=layer_id,
        )
        
        self._copy_generic_attention_weights(old_module, new_attn)
        
        return new_attn
    
    def _copy_qwen2_attention_weights(self, old_module: nn.Module, new_module):
        """复制 Qwen2 注意力层权重"""
        try:
            with torch.no_grad():
                # 复制 Q/K/V 投影权重
                if hasattr(old_module, 'q_proj') and hasattr(new_module, 'q_proj'):
                    new_module.q_proj.weight.copy_(old_module.q_proj.weight)
                    if (hasattr(old_module.q_proj, 'bias') and old_module.q_proj.bias is not None and
                        hasattr(new_module.q_proj, 'bias') and new_module.q_proj.bias is not None):
                        new_module.q_proj.bias.copy_(old_module.q_proj.bias)
                
                if hasattr(old_module, 'k_proj') and hasattr(new_module, 'k_proj'):
                    new_module.k_proj.weight.copy_(old_module.k_proj.weight)
                    if (hasattr(old_module.k_proj, 'bias') and old_module.k_proj.bias is not None and
                        hasattr(new_module.k_proj, 'bias') and new_module.k_proj.bias is not None):
                        new_module.k_proj.bias.copy_(old_module.k_proj.bias)
                
                if hasattr(old_module, 'v_proj') and hasattr(new_module, 'v_proj'):
                    new_module.v_proj.weight.copy_(old_module.v_proj.weight)
                    if (hasattr(old_module.v_proj, 'bias') and old_module.v_proj.bias is not None and
                        hasattr(new_module.v_proj, 'bias') and new_module.v_proj.bias is not None):
                        new_module.v_proj.bias.copy_(old_module.v_proj.bias)
                
                # 复制输出投影权重
                if hasattr(old_module, 'o_proj') and hasattr(new_module, 'o_proj'):
                    new_module.o_proj.weight.copy_(old_module.o_proj.weight)
                    if (hasattr(old_module.o_proj, 'bias') and old_module.o_proj.bias is not None and
                        hasattr(new_module.o_proj, 'bias') and new_module.o_proj.bias is not None):
                        new_module.o_proj.bias.copy_(old_module.o_proj.bias)
                        
        except Exception as e:
            logger.warning(f"Failed to copy weights: {e}")
            raise
        

    def _split_qkv_weights(self, old_module: nn.Module, new_module):
        """从联合 QKV 权重中分离"""
        if not hasattr(old_module, 'qkv_proj'):
            return
            
        qkv_weight = old_module.qkv_proj.weight
        qkv_bias = getattr(old_module.qkv_proj, 'bias', None)
        
        # 获取新模块的参数
        hidden_size = getattr(new_module, 'hidden_size', qkv_weight.shape[1])
        num_heads = getattr(new_module, 'num_heads', 12)
        num_kv_heads = getattr(new_module, 'num_kv_heads', num_heads)
        head_dim = hidden_size // num_heads if hidden_size and num_heads else 64
        
        q_size = num_heads * head_dim
        kv_size = num_kv_heads * head_dim
        
        # 确保分割尺寸不超过总尺寸
        total_size = qkv_weight.shape[0]
        if q_size + 2 * kv_size <= total_size:
            sizes = [q_size, kv_size, kv_size]
        else:
            # 如果尺寸不匹配，尝试平均分割
            chunk_size = total_size // 3
            sizes = [chunk_size, chunk_size, total_size - 2 * chunk_size]
        
        try:
            q_weight, k_weight, v_weight = torch.split(qkv_weight, sizes, dim=0)
            
            if hasattr(new_module, 'q_proj'):
                new_module.q_proj.weight.copy_(q_weight)
            if hasattr(new_module, 'k_proj'):
                new_module.k_proj.weight.copy_(k_weight)
            if hasattr(new_module, 'v_proj'):
                new_module.v_proj.weight.copy_(v_weight)
            
            if qkv_bias is not None:
                q_bias, k_bias, v_bias = torch.split(qkv_bias, sizes)
                if hasattr(new_module, 'q_proj') and hasattr(new_module.q_proj, 'bias'):
                    new_module.q_proj.bias.copy_(q_bias)
                if hasattr(new_module, 'k_proj') and hasattr(new_module.k_proj, 'bias'):
                    new_module.k_proj.bias.copy_(k_bias)
                if hasattr(new_module, 'v_proj') and hasattr(new_module.v_proj, 'bias'):
                    new_module.v_proj.bias.copy_(v_bias)
        except Exception as e:
            logger.warning(f"Failed to split QKV weights: {e}")
            raise
        
    def _copy_generic_attention_weights(self, old_module: nn.Module, new_module):
        """复制通用注意力层权重"""
        try:
            with torch.no_grad():
                if (hasattr(old_module, 'q_proj') and hasattr(old_module, 'k_proj') and 
                    hasattr(old_module, 'v_proj') and hasattr(new_module, 'q_proj') and
                    hasattr(new_module, 'k_proj') and hasattr(new_module, 'v_proj')):
                    
                    new_module.q_proj.weight.copy_(old_module.q_proj.weight)
                    new_module.k_proj.weight.copy_(old_module.k_proj.weight)
                    new_module.v_proj.weight.copy_(old_module.v_proj.weight)
                    
                    if (hasattr(old_module.q_proj, 'bias') and old_module.q_proj.bias is not None and
                        hasattr(new_module.q_proj, 'bias') and new_module.q_proj.bias is not None):
                        new_module.q_proj.bias.copy_(old_module.q_proj.bias)
                    if (hasattr(old_module.k_proj, 'bias') and old_module.k_proj.bias is not None and
                        hasattr(new_module.k_proj, 'bias') and new_module.k_proj.bias is not None):
                        new_module.k_proj.bias.copy_(old_module.k_proj.bias)
                    if (hasattr(old_module.v_proj, 'bias') and old_module.v_proj.bias is not None and
                        hasattr(new_module.v_proj, 'bias') and new_module.v_proj.bias is not None):
                        new_module.v_proj.bias.copy_(old_module.v_proj.bias)
                        
                elif hasattr(old_module, 'qkv_proj'):
                    # 处理联合 QKV 投影
                    self._split_qkv_weights(old_module, new_module)
                    
                if (hasattr(old_module, 'o_proj') and hasattr(new_module, 'o_proj')):
                    new_module.o_proj.weight.copy_(old_module.o_proj.weight)
                    if (hasattr(old_module.o_proj, 'bias') and old_module.o_proj.bias is not None and
                        hasattr(new_module.o_proj, 'bias') and new_module.o_proj.bias is not None):
                        new_module.o_proj.bias.copy_(old_module.o_proj.bias)
                        
        except Exception as e:
            logger.warning(f"Failed to copy weights: {e}")
            raise
        