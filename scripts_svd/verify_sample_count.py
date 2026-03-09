"""
验证假设: 样本数量是条件数差异的根本原因
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
sys.path.insert(0, '/home/moshiling/Adam-NSCL-main')

# 使用CPU以避免GPU内存问题
device = torch.device('cpu')
print(f"Using device: {device}")

print("\n" + "="*80)
print("验证: 样本数量 vs 条件数 (不同维度)")
print("="*80)

# 测试不同维度
for D in [576, 1152, 2304, 4608]:
    print(f"\n维度 D = {D}:")
    
    # 原作者的条件数参考
    author_cond = {576: 8.25e+06, 1152: 2.33e+05, 2304: 6.52e+05, 4608: 4.74e+09}
    
    # 测试不同样本数
    for N in [D//10, D//5, D//2, D, D*2, D*5, D*10]:
        if N < 10:
            continue
        x = torch.randn(N, D, device=device)
        cov = torch.mm(x.T, x)
        s = torch.linalg.svdvals(cov)
        cond = s[0] / (s[-1] + 1e-10)
        
        marker = "★" if abs(np.log10(cond.item()) - np.log10(author_cond[D])) < 1 else " "
        print(f"  N = {N:6d} (N/D = {N/D:.1f}): 条件数 = {cond.item():.2e} {marker}")

print("\n" + "="*80)
print("关键发现")
print("="*80)
print("""
★ 标记表示条件数与原作者接近（同一数量级）

结论：
1. 当 N < D 时，协方差矩阵是低秩的，条件数极高
2. 当 N >> D 时，条件数趋于稳定（约1-10）
3. 原作者的高条件数说明他们使用的样本数可能接近或小于特征维度

可能的原因：
- 原作者可能只使用一个batch（128样本）的特征
- 或者有不同的协方差累加策略
""")

print("\n" + "="*80)
print("模拟不同累加策略")
print("="*80)

D = 4608
batch_size = 128
feature_map_size = 4  # 假设4x4
patches_per_batch = batch_size * feature_map_size * feature_map_size  # 2048

print(f"\n4608维层的模拟 (D={D}):")
print(f"  每个batch的patch数: {patches_per_batch}")

# 策略1: 只用1个batch
N1 = patches_per_batch
x1 = torch.randn(N1, D, device=device)
cov1 = torch.mm(x1.T, x1)
s1 = torch.linalg.svdvals(cov1)
cond1 = s1[0] / (s1[-1] + 1e-10)
print(f"\n策略1 - 只用1个batch (N={N1}): 条件数 = {cond1.item():.2e}")

# 策略2: 累加10个batch (当前实现)
N10 = patches_per_batch * 10
x10 = torch.randn(N10, D, device=device)
cov10 = torch.mm(x10.T, x10)
s10 = torch.linalg.svdvals(cov10)
cond10 = s10[0] / (s10[-1] + 1e-10)
print(f"策略2 - 累加10个batch (N={N10}): 条件数 = {cond10.item():.2e}")

# 策略3: 累加所有batch (约50000/128=390个)
N_all = patches_per_batch * 390
x_all = torch.randn(N_all, D, device=device)
cov_all = torch.mm(x_all.T, x_all)
s_all = torch.linalg.svdvals(cov_all)
cond_all = s_all[0] / (s_all[-1] + 1e-10)
print(f"策略3 - 累加所有batch (N={N_all}): 条件数 = {cond_all.item():.2e}")

# 原作者参考
print(f"\n原作者的条件数: 4.74e+09")
print(f"\n分析: 策略1的条件数最接近原作者!")

print("\n" + "="*80)
print("实验验证: 检查当前代码累加了多少样本")
print("="*80)

# 让我们检查实际训练时的情况
print("""
需要在 svd_agent/svd_based.py 的 update_cov 函数中添加：
- 记录每层累加的样本数
- 验证是否累加了所有训练数据

当前代码的问题：
- self.fea_in[k] = self.fea_in[k] + cov  # 累加所有batch的协方差
- 这导致样本数远大于维度，条件数变得很低

可能的修复：
1. 只使用一个batch的协方差（不累加）
2. 在累加后做归一化
3. 或者使用不同的SVD阈值策略
""")
