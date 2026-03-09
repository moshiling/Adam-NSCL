#!/usr/bin/env python3
"""
诊断脚本：分析协方差矩阵的条件数差异
目标：找出为什么我们的条件数比原作者低1000-10000倍
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, '/home/moshiling/Adam-NSCL-main')

from collections import defaultdict
import re


def analyze_fea_in_statistics(model, dataloader, device='cuda'):
    """
    分析每一层的输入特征统计信息
    """
    fea_in_stats = defaultdict(dict)
    fea_in_cov = defaultdict(dict)
    
    # 注册钩子
    hooks = []
    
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
                
                # 收集统计信息
                if name not in fea_in_stats:
                    fea_in_stats[name] = {
                        'mean': [],
                        'std': [],
                        'min': [],
                        'max': [],
                        'shape': x.shape,
                        'samples': 0
                    }
                
                stats = fea_in_stats[name]
                stats['mean'].append(x.mean().item())
                stats['std'].append(x.std().item())
                stats['min'].append(x.min().item())
                stats['max'].append(x.max().item())
                stats['samples'] += x.shape[0]
                
                # 累积协方差矩阵
                cov = torch.mm(x.transpose(0, 1), x)
                if name not in fea_in_cov or len(fea_in_cov[name]) == 0:
                    fea_in_cov[name] = cov
                else:
                    fea_in_cov[name] = fea_in_cov[name] + cov
                    
        return hook
    
    # 注册钩子
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and not bool(re.match('last', name)):
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                hooks.append(module.register_forward_hook(
                    make_hook(name, module.weight)
                ))
    
    # 前向传播收集数据
    model.eval()
    with torch.no_grad():
        for i, (inputs, target, task) in enumerate(dataloader):
            inputs = inputs.to(device)
            model(inputs)
            if i >= 10:  # 只用部分数据诊断
                break
    
    # 移除钩子
    for h in hooks:
        h.remove()
    
    # 分析协方差矩阵
    print("\n" + "="*80)
    print("协方差矩阵诊断报告")
    print("="*80)
    
    results = []
    for name, cov in fea_in_cov.items():
        # 计算条件数
        try:
            _, S, _ = torch.svd(cov, some=False)
            cond = (S[0] / S[-1]).item() if S[-1] > 1e-10 else float('inf')
            
            # 特征值统计
            eigenvalues = S.cpu().numpy()
            
            stats = fea_in_stats[name]
            
            result = {
                'name': name,
                'cov_shape': tuple(cov.shape),
                'cond': cond,
                'max_eigenvalue': eigenvalues[0],
                'min_eigenvalue': eigenvalues[-1],
                'eigenvalue_range': (eigenvalues[-1], eigenvalues[0]),
                'mean_fea': np.mean(stats['mean']),
                'std_fea': np.mean(stats['std']),
                'samples': stats['samples'],
                'cov_trace': cov.trace().item(),
                'cov_max': cov.max().item(),
            }
            results.append(result)
            
            print(f"\n层: {name}")
            print(f"  协方差矩阵维度: {result['cov_shape']}")
            print(f"  条件数: {result['cond']:.2e}")
            print(f"  特征值范围: [{result['min_eigenvalue']:.2e}, {result['max_eigenvalue']:.2e}]")
            print(f"  特征均值: {result['mean_fea']:.4f}")
            print(f"  特征标准差: {result['std_fea']:.4f}")
            print(f"  样本数: {result['samples']}")
            print(f"  协方差迹: {result['cov_trace']:.2e}")
            print(f"  协方差最大值: {result['cov_max']:.2e}")
            
        except Exception as e:
            print(f"\n层 {name} 分析失败: {e}")
    
    return results


def compare_with_author():
    """
    与原作者结果对比
    """
    # 原作者的部分条件数数据
    author_cond = {
        '27': 340182.6875,
        '576': 8253872.5,
        '1152': 233109.640625,
        '2304': 651951.75,
        '4608': 4743414272.0,
        '128': 11455.1474609375,
        '256': 43584.22265625,
    }
    
    print("\n" + "="*80)
    print("与原作者条件数对比（目标范围）")
    print("="*80)
    print(f"{'维度':>10} | {'原作者条件数':>15} | 备注")
    print("-"*50)
    for dim, cond in sorted(author_cond.items(), key=lambda x: int(x[0])):
        print(f"{dim:>10} | {cond:>15.2e} | 目标: 应接近此值")
    
    print("\n诊断建议:")
    print("1. 如果条件数差距>100倍, 检查输入特征预处理")
    print("2. 如果协方差迹差距>1000倍, 检查样本累积逻辑")
    print("3. 如果特征均值!=0, 可能需要中心化处理")


if __name__ == '__main__':
    print("开始诊断协方差矩阵...")
    
    # 首先显示原作者的目标值
    compare_with_author()
    
    # 然后运行实际诊断（需要模型和数据）
    print("\n" + "="*80)
    print("注意: 完整诊断需要在训练脚本中运行此模块")
    print("="*80)
    print("""
使用方法:
1. 在 svd_agent.py 的 update_optim_transforms() 中添加:
   
   from scripts_svd.diagnose_cov import analyze_fea_in_statistics
   results = analyze_fea_in_statistics(self.model, train_loader)

2. 或者在 main.py 训练完第一个任务后调用
""")
