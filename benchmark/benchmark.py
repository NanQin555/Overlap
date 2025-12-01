# benchmark_comparison.py
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from baseline_inference import BaselineInference
from optimized_inference import OptimizedInference
import time
from typing import Dict, Any

class InferenceBenchmark:
    """推理性能对比测试框架"""
    
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 确保tokenizer有pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
    def load_model(self) -> torch.nn.Module:
        """加载模型"""
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32
        )
        return model
    
    def prepare_inputs(self, prompts: list) -> Dict[str, torch.Tensor]:
        """准备输入数据"""
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        return encoded
    
    def run_benchmark(self, prompts: list, max_new_tokens: int = 10) -> Dict[str, Any]:
        """运行完整的性能对比测试"""
        print("Loading model...")
        model = self.load_model()
        
        print("Preparing inputs...")
        inputs = self.prepare_inputs(prompts)
        input_ids = inputs["input_ids"]
        
        # 初始化分布式环境（如果可用）
        comm_group = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            comm_group = dist.group.WORLD
        
        # 创建baseline和优化版本的推理器
        baseline_inference = BaselineInference(model, self.device)
        
        # 重新加载模型用于优化版本（避免状态冲突）
        model_opt = self.load_model()
        optimized_inference = OptimizedInference(model_opt, self.device, comm_group)
        
        print("Running baseline inference...")
        baseline_results = baseline_inference.generate(
            input_ids, max_new_tokens=max_new_tokens
        )
        
        print("Running optimized inference...")
        optimized_results = optimized_inference.generate(
            input_ids, max_new_tokens=max_new_tokens
        )
        
        # 生成结果对比
        baseline_generated_text = self.tokenizer.decode(
            input_ids[0].tolist() + baseline_results["generated_tokens"]
        )
        optimized_generated_text = self.tokenizer.decode(
            input_ids[0].tolist() + optimized_results["generated_tokens"]
        )
        
        # 性能指标对比
        performance_comparison = {
            "baseline": {
                "prefill_time": baseline_results["prefill_time"],
                "total_decode_time": baseline_results["total_decode_time"],
                "avg_decode_time": baseline_results["avg_decode_time"],
                "generated_text": baseline_generated_text
            },
            "optimized": {
                "prefill_time": optimized_results["prefill_time"],
                "total_decode_time": optimized_results["total_decode_time"],
                "avg_decode_time": optimized_results["avg_decode_time"],
                "generated_text": optimized_generated_text
            },
            "comparison": {
                "prefill_speedup": baseline_results["prefill_time"] / optimized_results["prefill_time"],
                "decode_speedup": baseline_results["total_decode_time"] / optimized_results["total_decode_time"],
                "results_match": baseline_generated_text == optimized_generated_text
            }
        }
        
        return performance_comparison

def main():
    """主函数"""
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 初始化分布式环境（如果需要）
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        try:
            dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        except:
            print("Distributed training not available, running single process")
    
    # 创建benchmark实例
    benchmark = InferenceBenchmark("gpt2", device)  # 可以替换为其他模型
    
    # 测试提示词
    test_prompts = [
        "The future of artificial intelligence is",
        "Machine learning has revolutionized",
        "Natural language processing enables computers to"
    ]
    
    # 运行benchmark
    results = benchmark.run_benchmark(test_prompts, max_new_tokens=5)
    
    # 打印结果
    print("\n" + "="*50)
    print("INFERENCE BENCHMARK RESULTS")
    print("="*50)
    
    print(f"\nBaseline Results:")
    print(f"  Prefill Time: {results['baseline']['prefill_time']:.4f}s")
    print(f"  Total Decode Time: {results['baseline']['total_decode_time']:.4f}s")
    print(f"  Average Decode Time: {results['baseline']['avg_decode_time']:.4f}s")
    print(f"  Generated Text: {results['baseline']['generated_text'][:100]}...")
    
    print(f"\nOptimized Results:")
    print(f"  Prefill Time: {results['optimized']['prefill_time']:.4f}s")
    print(f"  Total Decode Time: {results['optimized']['total_decode_time']:.4f}s")
    print(f"  Average Decode Time: {results['optimized']['avg_decode_time']:.4f}s")
    print(f"  Generated Text: {results['optimized']['generated_text'][:100]}...")
    
    print(f"\nPerformance Comparison:")
    print(f"  Prefill Speedup: {results['comparison']['prefill_speedup']:.2f}x")
    print(f"  Decode Speedup: {results['comparison']['decode_speedup']:.2f}x")
    print(f"  Results Match: {results['comparison']['results_match']}")

if __name__ == "__main__":
    main()