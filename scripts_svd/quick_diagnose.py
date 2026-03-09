#!/usr/bin/env python3
"""
快速诊断脚本：直接分析协方差矩阵特性
无需完整训练，只需遍历一遍数据集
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

# 导入必要模块
from models import resnet

def quick_diagnose():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 加载模型
    model = resnet.resnet18()
    model = model.to(device)
    model.eval()
    
    # 加载CIFAR-100数据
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
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, num_workers=4)
    print(f"Train loader batches: {len(train_loader)}")
    
    # 收集协方差矩阵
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
                
                # 统计信息
                stats = fea_in_stats[name]
                stats['count'] += 1
                stats['mean_sum'] += x.mean().item()
                stats['std_sum'] += x.std().item()
                stats['shape'] = x.shape
                
                # 累积协方差矩阵
                cov = torch.mm(x.transpose(0, 1), x)
                if name not in fea_in_cov:
                    fea_in_cov[name] = cov
                else:
                    fea_in_cov[name] = fea_in_cov[name] + cov
        return hook
    
    # 注册钩子
    hooks = []
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and not bool(re.match('last', name)):
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                hooks.append(module.register_forward_hook(make_hook(name, module.weight)))
    
    # 前向传播
    print("Running forward passes to collect covariance matrices...")
    with torch.no_grad():
        for i, (inputs, target) in enumerate(train_loader):
            inputs = inputs.to(device)
            model(inputs)
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(train_loader)} batches")
            if i >= 500:  # 只用部分数据，加速诊断
                break
    
    # 移除钩子
    for h in hooks:
        h.remove()
    
    # 分析结果
    print("\n" + "="*90)
    print("协方差矩阵诊断报告")
    print("="*90)
    
    print(f"\n{'层名称':<30} | {'维度':>8} | {'条件数':>15} | {'最大特征值':>12} | {'最小特征值':>12} | {'均值':>8} | {'标准差':>8}")
    print("-"*120)
    
    results = []
    for name, cov in sorted(fea_in_cov.items()):
        try:
            _, S, _ = torch.svd(cov, some=False)
            cond = (S[0] / S[-1]).item() if S[-1] > 1e-10 else float('inf')
            
            stats = fea_in_stats[name]
            mean_val = stats['mean_sum'] / stats['count']
            std_val = stats['std_sum'] / stats['count']
            
            dim = cov.shape[0]
            max_eig = S[0].item()
            min_eig = S[-1].item()
            
            print(f"{name:<30} | {dim:>8} | {cond:>15.2e} | {max_eig:>12.2e} | {min_eig:>12.2e} | {mean_val:>8.4f} | {std_val:>8.4f}")
            
            results.append({
                'name': name,
                'dim': dim,
                'cond': cond,
                'max_eig': max_eig,
                'min_eig': min_eig,
                'mean': mean_val,
                'std': std_val
            })
        except Exception as e:
            print(f"{name:<30} | 分析失败: {e}")
    
    # 与原作者对比
    print("\n" + "="*90)
    print("与原作者条件数对比")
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
    
    print(f"\n{'维度':>8} | {'原作者':>15} | {'我们的':>15} | {'倍数差异':>12} | {'状态'}")
    print("-"*70)
    
    for r in results:
        dim = r['dim']
        our_cond = r['cond']
        if dim in author_cond:
            auth_cond = author_cond[dim]
            ratio = auth_cond / our_cond
            status = "✓ OK" if 0.1 < ratio < 10 else "✗ 差距过大"
            print(f"{dim:>8} | {auth_cond:>15.2e} | {our_cond:>15.2e} | {ratio:>12.1f}x | {status}")
    
    print("\n" + "="*90)
    print("诊断结论")
    print("="*90)
    
    # 检查问题
    issues = []
    for r in results:
        dim = r['dim']
        if dim in author_cond:
            ratio = author_cond[dim] / r['cond']
            if ratio > 100:
                issues.append(f"- 维度 {dim}: 条件数比原作者低 {ratio:.0f} 倍")
    
    if issues:
        print("\n发现问题:")
        for issue in issues:
            print(issue)
        print("\n可能原因:")
        print("1. 输入特征的分布不同（预处理差异）")
        print("2. 样本累积数量不同")
        print("3. 模型权重初始化差异")
        print("4. 数据增强策略差异")
    else:
        print("\n未发现明显问题，条件数在合理范围内")
    
    return results


if __name__ == '__main__':
    results = quick_diagnose()
