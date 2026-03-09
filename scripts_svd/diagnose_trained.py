#!/usr/bin/env python3
"""
诊断脚本2：模拟训练后的特征分布
检验假设：训练后的特征更加稀疏/结构化，导致条件数下降
"""

import sys
sys.path.insert(0, '/home/moshiling/Adam-NSCL-main')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from collections import defaultdict
import re
import os

from models import resnet

def diagnose_trained_model():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 查找最近的checkpoint
    log_dirs = sorted([d for d in os.listdir('/home/moshiling/Adam-NSCL-main/log') 
                       if d.startswith('2026')], reverse=True)
    
    print(f"Available log directories: {log_dirs[:5]}")
    
    # 加载随机初始化模型
    model = resnet.resnet18()
    model = model.to(device)
    
    # 模拟训练效果：使用BN的running mean/var
    # 这会影响特征分布
    model.train()  # 切换到训练模式
    
    # 加载数据
    print("Loading CIFAR-100 data...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    train_dataset = datasets.CIFAR100(
        root='/home/moshiling/data',
        train=True,
        download=False,
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    
    # 先做一些训练迭代来更新BN统计量
    print("\n模拟训练过程（更新BN统计量）...")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(3):  # 只训练3个epoch
        for i, (inputs, target) in enumerate(train_loader):
            inputs, target = inputs.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(inputs)
            # 简化：只用前10类
            loss = criterion(output, target % 10)
            loss.backward()
            optimizer.step()
            
            if i >= 50:  # 每个epoch只用50个batch
                break
        print(f"  Epoch {epoch+1}/3 完成")
    
    # 切换到eval模式并收集协方差矩阵
    model.eval()
    print("\n收集训练后的协方差矩阵...")
    
    fea_in_cov = {}
    fea_in_stats = defaultdict(lambda: {'count': 0, 'mean_sum': 0, 'std_sum': 0})
    
    def make_hook(name, weight):
        def hook(module, fea_in, fea_out):
            with torch.no_grad():
                if isinstance(module, nn.Linear):
                    x = fea_in[0]
                elif isinstance(module, nn.Conv2d):
                    x = F.unfold(
                        fea_in[0], 
                        kernel_size=module.kernel_size, 
                        padding=module.padding, 
                        stride=module.stride
                    )
                    x = x.permute(0, 2, 1).reshape(-1, x.shape[1])
                else:
                    return
                
                stats = fea_in_stats[name]
                stats['count'] += 1
                stats['mean_sum'] += x.mean().item()
                stats['std_sum'] += x.std().item()
                
                cov = torch.mm(x.transpose(0, 1), x)
                if name not in fea_in_cov:
                    fea_in_cov[name] = cov
                else:
                    fea_in_cov[name] = fea_in_cov[name] + cov
        return hook
    
    hooks = []
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and not bool(re.match('last', name)):
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                hooks.append(module.register_forward_hook(make_hook(name, module.weight)))
    
    with torch.no_grad():
        for i, (inputs, target) in enumerate(train_loader):
            inputs = inputs.to(device)
            model(inputs)
            if i >= 500:
                break
    
    for h in hooks:
        h.remove()
    
    # 分析结果
    print("\n" + "="*90)
    print("训练后的协方差矩阵诊断")
    print("="*90)
    
    author_cond = {
        27: 340182.6875,
        64: 7941.56,
        128: 11455.15,
        256: 43584.22,
        576: 8253872.5,
        1152: 233109.64,
        2304: 651951.75,
        4608: 4743414272.0,
    }
    
    print(f"\n{'层名称':<30} | {'维度':>8} | {'我们条件数':>15} | {'原作者':>15} | {'倍数':>10}")
    print("-"*90)
    
    for name, cov in sorted(fea_in_cov.items()):
        try:
            _, S, _ = torch.svd(cov, some=False)
            cond = (S[0] / S[-1]).item() if S[-1] > 1e-10 else float('inf')
            dim = cov.shape[0]
            
            auth_cond = author_cond.get(dim, None)
            if auth_cond:
                ratio = auth_cond / cond
                print(f"{name:<30} | {dim:>8} | {cond:>15.2e} | {auth_cond:>15.2e} | {ratio:>10.1f}x")
            else:
                print(f"{name:<30} | {dim:>8} | {cond:>15.2e} | {'N/A':>15} | {'N/A':>10}")
        except Exception as e:
            print(f"{name:<30} | 分析失败: {e}")


if __name__ == '__main__':
    diagnose_trained_model()
