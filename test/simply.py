import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.distributed as dist
from overlap.wrapper import OverlapModelWrapper

# import logging
# import overlap.logger as log

# log.setup_logging()
# logger = logging.getLogger(__name__)
def setup_distributed():
    if not dist.is_initialized():
        # 添加设备ID以避免警告
        dist.init_process_group(backend="nccl", init_method="env://")
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # set current GPU
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    
    if rank == 0:
        print(f"Process {rank}/{world_size-1} initialized on GPU {rank}")
    return rank, world_size

def sample_next_token(logits, temperature=0.5, top_k=50, top_p=0.95):
    """
    使用top-k和nucleus采样来生成下一个token
    """
    # 应用温度缩放
    logits = logits / temperature
    
    # Top-k过滤
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
        logits[indices_to_remove] = -float('Inf')
    
    # Nucleus (top-p)过滤
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        
        # 移除累积概率超过top_p的token
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # 确保至少保留一个token
        sorted_indices_to_remove[..., 0] = 0
        
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[..., indices_to_remove] = -float('Inf')
    
    # 采样
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, 1)
    
    return next_token

def main():
    # set up distributed
    rank, world_size = setup_distributed()

    # load origin model and tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if rank == 0:
        print(f"Rank {rank}: Loading model and tokenizer...")
    
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    
    # set communication group
    comm_group = dist.group.WORLD
    
    # if rank == 0:
    #     for name, mod in model.named_modules():
    #         if "attention" in name.lower() or "Attention" in str(type(mod)):
    #             print(f"[DEBUG] {name}: {type(mod)}")
    #             if hasattr(mod, 'num_heads'):
    #                 print(f"  num_heads={mod.num_heads}, num_kv_heads={getattr(mod, 'num_key_value_heads', 'N/A')}, hidden_size={getattr(mod, 'hidden_size', 'N/A')}")

    # warp model
    if rank == 0:
        print(f"Rank {rank}: Wrapping model...")
    wrapped_model = OverlapModelWrapper(model, comm_group=comm_group)
    
    # set device
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    wrapped_model = wrapped_model.to(device)
    
    if rank == 0:
        print(f"Rank {rank}: Model loaded on {device}")
    
    # 生成参数
    max_new_tokens = 80  # 减少生成token数以便测试
    temperature = 0.7
    top_k = 50
    top_p = 0.95
    
    # 所有进程都需要知道是否应该停止生成
    should_stop = torch.tensor([0], dtype=torch.long, device=device)
    
    if rank == 0:
        # 用户输入真实的prompt
        prompt = "人工智能的未来发展怎么样？"
        print(f"Rank {rank}: Input prompt: {prompt}")
        print(f"Rank {rank}: Generating up to {max_new_tokens} tokens")
        
        # 编码输入
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device)
        
        print(f"Rank {rank}: Input shape: {input_ids.shape}")
    else:
        # 其他进程创建占位符
        input_ids = None
        attention_mask = None
    
    # 广播输入数据的长度信息
    if rank == 0:
        seq_len = torch.tensor([input_ids.shape[1]], dtype=torch.long, device=device)
    else:
        seq_len = torch.tensor([0], dtype=torch.long, device=device)
    
    dist.broadcast(seq_len, src=0)
    
    # 广播实际的输入数据
    if rank != 0:
        input_ids = torch.empty((1, seq_len.item()), dtype=torch.long, device=device)
        attention_mask = torch.empty((1, seq_len.item()), dtype=torch.long, device=device)
    
    dist.broadcast(input_ids, src=0)
    dist.broadcast(attention_mask, src=0)
    
    # 存储生成的token
    generated_tokens = []
    
    with torch.no_grad():
        # Prefill阶段
        outputs = wrapped_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True
        )
        
        # === 仅 rank 0 采样并广播 ===
        if rank == 0:
            next_token_logits = outputs.logits[:, -1, :]
            next_token = sample_next_token(next_token_logits, temperature, top_k, top_p)
            generated_tokens.append(next_token)
            # 立即广播给其他 rank
            dist.broadcast(next_token, src=0)
        else:
            # 其他 rank 接收 next_token
            next_token = torch.empty((1, 1), dtype=torch.long, device=device)
            dist.broadcast(next_token, src=0)
        
        # Decode阶段
        past_key_values = outputs.past_key_values
        
        # 所有进程都执行相同的循环次数
        for step in range(max_new_tokens - 1):
            # 广播停止信号（从上一步传下来）
            dist.broadcast(should_stop, src=0)
            
            # 如果收到停止信号，则退出循环
            if should_stop.item() == 1:
                if rank == 0:
                    print(f"Rank {rank}: Stopping generation early at step {step}")
                break
            
            # 生成下一个token（所有 rank 都要执行 forward 以更新 past_key_values）
            outputs = wrapped_model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True
            )
            
            # === 仅 rank 0 采样并检查结束条件 ===
            if rank == 0:
                next_token_logits = outputs.logits[:, -1, :]
                next_token = sample_next_token(next_token_logits, temperature, top_k, top_p)
                generated_tokens.append(next_token)

                # 检查是否应该停止
                token_id = next_token.item()
                # 获取 eos_token_id
                eos_token_id = tokenizer.eos_token_id
                eos_ids = {eos_token_id} if eos_token_id is not None else set()
                # 添加已知的 Qwen 结束符
                eos_ids.update([151643, 151645])
                
                if token_id in eos_ids:
                    print(f"Rank {rank}: Detected EOS token {token_id}, will stop generation")
                    should_stop[0] = 1
                
                # 立即广播 next_token 和 should_stop
                dist.broadcast(next_token, src=0)
                dist.broadcast(should_stop, src=0)
            else:
                # 其他 rank：接收 next_token 和 should_stop
                next_token = torch.empty((1, 1), dtype=torch.long, device=device)
                dist.broadcast(next_token, src=0)
                dist.broadcast(should_stop, src=0)
            
            # 更新 past_key_values（所有 rank 都需要）
            past_key_values = outputs.past_key_values
    
    # 在rank 0上收集并打印结果
    if rank == 0 and generated_tokens:
        try:
            # 收集所有生成的token
            generated_ids = torch.cat(generated_tokens, dim=1)
            
            # 解码生成的文本
            full_input_ids = torch.cat([input_ids, generated_ids], dim=1)
            generated_text = tokenizer.decode(full_input_ids[0], skip_special_tokens=True)
            
            print(f"Rank {rank}: Generated text:")
            print("-" * 60)
            print(generated_text)
            print("-" * 60)
        except Exception as e:
            print(f"Rank {rank}: Error in text generation: {e}")
    
    # 确保所有进程都到达这里
    try:
        dist.barrier()
    except Exception as e:
        if rank == 0:
            print(f"Warning: barrier failed with error: {e}")
    
    if rank == 0:
        print(f"Rank {rank}: Text generation completed successfully")
    
    # 清理分布式环境
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except:
        pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        if dist.is_initialized() and dist.get_rank() == 0:
            print("Interrupted by user")
        # 确保所有进程都能退出
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except:
            pass



