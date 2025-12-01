import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel
import time

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )
    
    def forward(self, x):
        return self.layers(x)

def main():
    # 检查是否有多个 GPU
    if torch.cuda.device_count() < 2:
        print(f"Warning: Only {torch.cuda.device_count()} GPU(s) available, need 2 for this demo")
        return
    
    print(f"Using {torch.cuda.device_count()} GPUs")
    
    # 初始化模型
    model = SimpleModel().cuda()
    
    # 使用 DataParallel 将模型分布到多卡
    model = DataParallel(model)  # 默认使用所有可见 GPU
    
    # 创建输入数据（batch_size=32）
    batch_size = 32
    inputs = torch.randn(batch_size, 1024).cuda()
    
    print(f"Input shape: {inputs.shape}")
    print(f"Model is wrapped with DataParallel: {isinstance(model, DataParallel)}")
    
    # 推理
    model.eval()
    with torch.no_grad():
        start_time = time.time()
        outputs = model(inputs)
        end_time = time.time()
    
    print(f"Output shape: {outputs.shape}")
    print(f"Inference time: {end_time - start_time:.4f}s")
    
    # 验证输出
    print(f"Output mean: {outputs.mean().item():.4f}")
    print("✅ Inference completed successfully on multiple GPUs")

if __name__ == "__main__":
    main()



