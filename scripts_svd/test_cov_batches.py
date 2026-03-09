"""测试不同 batch 数对协方差条件数的影响"""
import sys
sys.path.insert(0, '/home/moshiling/Adam-NSCL-main')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from models.resnet import resnet18
from collections import defaultdict

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# 加载数据
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
])
dataset = datasets.CIFAR100(root='./data', train=True, download=True, transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

# 创建模型
model = resnet18(100).to(device)
model.eval()

# 收集协方差的 hook
fea_in_cov = defaultdict(lambda: None)

def make_hook(name):
    def hook(module, fea_in, fea_out):
        if isinstance(module, nn.Conv2d):
            kernel_size = module.kernel_size
            stride = module.stride
            padding = module.padding
            fea_in_ = F.unfold(fea_in[0], kernel_size=kernel_size, padding=padding, stride=stride)
            fea_in_ = fea_in_.permute(0, 2, 1).reshape(-1, fea_in_.shape[-1])
        else:
            fea_in_ = fea_in[0].view(fea_in[0].size(0), -1)
        
        cov = torch.mm(fea_in_.T, fea_in_)
        if fea_in_cov[name] is None:
            fea_in_cov[name] = cov
        else:
            fea_in_cov[name] = fea_in_cov[name] + cov
    return hook

# 找到感兴趣的层
target_layers = {}
for name, m in model.named_modules():
    if isinstance(m, nn.Conv2d) and m.weight.shape[1] * m.kernel_size[0] * m.kernel_size[1] in [576, 1152, 2304, 4608]:
        dim = m.weight.shape[1] * m.kernel_size[0] * m.kernel_size[1]
        target_layers[name] = (m, dim)

print(f"目标层: {[(n, d) for n, (m, d) in target_layers.items()]}")

# 注册 hooks
handles = []
for name, (m, dim) in target_layers.items():
    handles.append(m.register_forward_hook(make_hook(name)))

# 测试不同 batch 数
print("\n测试不同 batch 数对协方差的影响:")
print("-" * 80)

for max_batches in [1, 2, 5, 10, 50, 100]:
    fea_in_cov.clear()
    
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(loader):
            if i >= max_batches:
                break
            inputs = inputs.to(device)
            model(inputs)
    
    print(f"\nbatches={max_batches} (samples={max_batches*32}):")
    
    for name, (m, dim) in target_layers.items():
        if name in fea_in_cov:
            cov = fea_in_cov[name]
            _, S, _ = torch.svd(cov, some=False)
            cond = S[0] / (S[-1] + 1e-10)
            
            # thres=10 保留计算
            threshold = S[-1] * 10
            retained = (S <= threshold).sum().item()
            
            print(f"  {name} (dim={dim}): cond={cond.item():.2e}, 保留={retained}/{dim} ({retained/dim*100:.1f}%)")

# 清理
for h in handles:
    h.remove()

print("\n" + "="*80)
print("原作者参考值:")
print("  4608层: cond=4.02e+09, 保留 5/4608 (0.1%)")
print("  2304层: cond=5.53e+05, 保留 1609/2304 (70%)")
