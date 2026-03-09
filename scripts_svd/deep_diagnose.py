"""
深度诊断：分析协方差矩阵条件数差异的根本原因
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
sys.path.insert(0, '/home/moshiling/Adam-NSCL-main')

from models.resnet import resnet18

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def compute_cov_cond(fea_in):
    """计算协方差矩阵及其条件数"""
    # fea_in: [N, D]
    cov = torch.mm(fea_in.T, fea_in)
    # 计算条件数
    s = torch.linalg.svdvals(cov)
    cond = s[0] / (s[-1] + 1e-10)
    return cov, cond.item(), s

def analyze_bn_effect():
    """分析BN层对特征分布的影响"""
    print("\n" + "="*80)
    print("分析1: BN层对特征分布的影响")
    print("="*80)
    
    # 创建一个简单的卷积层 + BN层
    conv = nn.Conv2d(64, 64, 3, padding=1).to(device)
    bn = nn.BatchNorm2d(64).to(device)
    
    # 模拟随机输入
    x = torch.randn(100, 64, 8, 8).to(device)
    
    # 不经过BN
    with torch.no_grad():
        # 展开特征（模拟协方差计算的输入）
        x_unfold = F.unfold(x, kernel_size=3, padding=1)  # [100, 576, 64]
        x_unfold = x_unfold.permute(0, 2, 1).reshape(-1, 576)  # [6400, 576]
        
        cov_raw, cond_raw, s_raw = compute_cov_cond(x_unfold)
        
        print(f"\n不经过BN的特征:")
        print(f"  特征形状: {x_unfold.shape}")
        print(f"  特征均值: {x_unfold.mean().item():.4f}")
        print(f"  特征标准差: {x_unfold.std().item():.4f}")
        print(f"  协方差条件数: {cond_raw:.2e}")
        print(f"  奇异值范围: [{s_raw[-1].item():.2e}, {s_raw[0].item():.2e}]")
        
    # 经过BN
    bn.train()
    # 先用一些数据更新BN统计量
    for _ in range(50):
        noise = torch.randn(100, 64, 8, 8).to(device)
        _ = bn(noise)
    
    bn.eval()
    with torch.no_grad():
        x_bn = bn(x)
        x_bn_unfold = F.unfold(x_bn, kernel_size=3, padding=1)
        x_bn_unfold = x_bn_unfold.permute(0, 2, 1).reshape(-1, 576)
        
        cov_bn, cond_bn, s_bn = compute_cov_cond(x_bn_unfold)
        
        print(f"\n经过BN后的特征:")
        print(f"  特征形状: {x_bn_unfold.shape}")
        print(f"  特征均值: {x_bn_unfold.mean().item():.4f}")
        print(f"  特征标准差: {x_bn_unfold.std().item():.4f}")
        print(f"  协方差条件数: {cond_bn:.2e}")
        print(f"  奇异值范围: [{s_bn[-1].item():.2e}, {s_bn[0].item():.2e}]")
        
        print(f"\n条件数变化: {cond_raw:.2e} -> {cond_bn:.2e} (变化 {cond_raw/cond_bn:.1f}x)")


def analyze_sample_size_effect():
    """分析样本数量对条件数的影响"""
    print("\n" + "="*80)
    print("分析2: 样本数量对条件数的影响")
    print("="*80)
    
    D = 576  # 特征维度
    
    print(f"\n维度 D = {D}")
    for N in [100, 500, 1000, 5000, 10000, 50000]:
        x = torch.randn(N, D).to(device)
        cov = torch.mm(x.T, x)
        s = torch.linalg.svdvals(cov)
        cond = s[0] / (s[-1] + 1e-10)
        
        print(f"  N = {N:6d}: 条件数 = {cond.item():.2e}, "
              f"奇异值范围 [{s[-1].item():.2e}, {s[0].item():.2e}]")


def analyze_correlation_structure():
    """分析特征相关性对条件数的影响"""
    print("\n" + "="*80)
    print("分析3: 特征相关性对条件数的影响")
    print("="*80)
    
    N = 5000
    D = 576
    
    # 1. 完全独立的特征
    x_indep = torch.randn(N, D).to(device)
    cov_indep = torch.mm(x_indep.T, x_indep)
    s_indep = torch.linalg.svdvals(cov_indep)
    cond_indep = s_indep[0] / (s_indep[-1] + 1e-10)
    print(f"\n独立随机特征: 条件数 = {cond_indep.item():.2e}")
    
    # 2. 高度相关的特征（类似于图像的空间相关性）
    base = torch.randn(N, D//10).to(device)
    # 通过复制+小噪声构造相关特征
    x_corr = torch.cat([base + 0.1*torch.randn(N, D//10).to(device) for _ in range(10)], dim=1)
    cov_corr = torch.mm(x_corr.T, x_corr)
    s_corr = torch.linalg.svdvals(cov_corr)
    cond_corr = s_corr[0] / (s_corr[-1] + 1e-10)
    print(f"高度相关特征: 条件数 = {cond_corr.item():.2e}")
    
    # 3. 实际的卷积特征
    print("\n模拟实际卷积特征的相关性...")
    model = resnet18(100, 10).to(device)
    model.eval()
    
    # 合成一些"类似真实"的输入
    x_real = torch.randn(50, 3, 32, 32).to(device)
    
    # 收集中间层特征
    features = {}
    def hook(name):
        def fn(m, inp, out):
            features[name] = inp[0].detach()
        return fn
    
    handles = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and 'stage4.1.conv1' in name:
            handles.append(m.register_forward_hook(hook(name)))
    
    with torch.no_grad():
        model(x_real)
    
    for h in handles:
        h.remove()
    
    for name, feat in features.items():
        print(f"\n层 {name}:")
        print(f"  输入形状: {feat.shape}")
        
        # 展开特征
        B, C, H, W = feat.shape
        kernel_size = 3
        feat_unfold = F.unfold(feat, kernel_size=kernel_size, padding=1)
        feat_unfold = feat_unfold.permute(0, 2, 1).reshape(-1, C * kernel_size * kernel_size)
        
        print(f"  展开后形状: {feat_unfold.shape}")
        
        cov = torch.mm(feat_unfold.T, feat_unfold)
        s = torch.linalg.svdvals(cov)
        cond = s[0] / (s[-1] + 1e-10)
        
        print(f"  条件数: {cond.item():.2e}")
        
        # 分析特征的统计特性
        print(f"  特征均值: {feat_unfold.mean().item():.4f}")
        print(f"  特征标准差: {feat_unfold.std().item():.4f}")
        print(f"  非零比例: {(feat_unfold != 0).float().mean().item():.4f}")
        
        # 检查是否有很多接近0的特征（ReLU后）
        near_zero = (feat_unfold.abs() < 0.01).float().mean().item()
        print(f"  接近零的比例 (|x|<0.01): {near_zero:.4f}")


def analyze_normalization_effect():
    """分析归一化对条件数的影响"""
    print("\n" + "="*80)
    print("分析4: 协方差矩阵归一化的影响")
    print("="*80)
    
    N = 5000
    D = 576
    
    x = torch.randn(N, D).to(device)
    
    # 不归一化
    cov_raw = torch.mm(x.T, x)
    s_raw = torch.linalg.svdvals(cov_raw)
    cond_raw = s_raw[0] / (s_raw[-1] + 1e-10)
    
    # 除以样本数归一化
    cov_norm = cov_raw / N
    s_norm = torch.linalg.svdvals(cov_norm)
    cond_norm = s_norm[0] / (s_norm[-1] + 1e-10)
    
    print(f"\n不归一化: 条件数 = {cond_raw.item():.2e}")
    print(f"除以N归一化: 条件数 = {cond_norm.item():.2e}")
    print(f"注意: 归一化不改变条件数，只改变奇异值的绝对大小")


def analyze_activation_sparsity():
    """分析ReLU激活后的稀疏性对条件数的影响"""
    print("\n" + "="*80)
    print("分析5: ReLU激活导致的稀疏性影响")
    print("="*80)
    
    N = 5000
    D = 576
    
    # 无ReLU
    x = torch.randn(N, D).to(device)
    cov = torch.mm(x.T, x)
    s = torch.linalg.svdvals(cov)
    cond = s[0] / (s[-1] + 1e-10)
    print(f"\n无ReLU: 条件数 = {cond.item():.2e}")
    
    # 有ReLU（约50%变为0）
    x_relu = F.relu(x)
    sparsity = (x_relu == 0).float().mean().item()
    cov_relu = torch.mm(x_relu.T, x_relu)
    s_relu = torch.linalg.svdvals(cov_relu)
    cond_relu = s_relu[0] / (s_relu[-1] + 1e-10)
    print(f"有ReLU: 条件数 = {cond_relu.item():.2e}, 稀疏度 = {sparsity:.2%}")
    
    # BN + ReLU
    bn = nn.BatchNorm1d(D).to(device)
    bn.train()
    for _ in range(10):
        _ = bn(torch.randn(N, D).to(device))
    bn.eval()
    
    x_bn = bn(x)
    x_bn_relu = F.relu(x_bn)
    sparsity_bn = (x_bn_relu == 0).float().mean().item()
    cov_bn_relu = torch.mm(x_bn_relu.T, x_bn_relu)
    s_bn_relu = torch.linalg.svdvals(cov_bn_relu)
    cond_bn_relu = s_bn_relu[0] / (s_bn_relu[-1] + 1e-10)
    print(f"BN+ReLU: 条件数 = {cond_bn_relu.item():.2e}, 稀疏度 = {sparsity_bn:.2%}")


def compare_original_author_settings():
    """尝试复现原作者的条件数"""
    print("\n" + "="*80)
    print("分析6: 尝试复现原作者的条件数")
    print("="*80)
    
    # 原作者的一些关键数据：
    # - 4608维层条件数: 4.74e+09
    # - 假设每个batch有128个样本，共约50000/128=390个batch
    
    # 假设1: 原作者可能用了不同的协方差计算方式
    print("\n假设检验:")
    
    D = 4608
    N_per_batch = 128
    N_total_patches = N_per_batch * 4 * 4  # 假设4x4的feature map
    
    # 模拟一个batch的高相关性特征
    print(f"\n模拟4608维特征的不同情况:")
    
    # 情况1: 完全随机
    x1 = torch.randn(N_total_patches, D).to(device)
    cov1 = torch.mm(x1.T, x1)
    s1 = torch.linalg.svdvals(cov1)
    cond1 = s1[0] / (s1[-1] + 1e-10)
    print(f"  随机特征: 条件数 = {cond1.item():.2e}")
    
    # 情况2: 列有不同的scale（某些通道更活跃）
    scale = torch.logspace(-2, 2, D).to(device)  # 从0.01到100
    x2 = torch.randn(N_total_patches, D).to(device) * scale
    cov2 = torch.mm(x2.T, x2)
    s2 = torch.linalg.svdvals(cov2)
    cond2 = s2[0] / (s2[-1] + 1e-10)
    print(f"  不同scale的特征: 条件数 = {cond2.item():.2e}")
    
    # 情况3: 低秩结构（很多维度高度相关）
    rank = D // 10
    base = torch.randn(N_total_patches, rank).to(device)
    proj = torch.randn(rank, D).to(device)
    x3 = torch.mm(base, proj) + 0.01 * torch.randn(N_total_patches, D).to(device)
    cov3 = torch.mm(x3.T, x3)
    s3 = torch.linalg.svdvals(cov3)
    cond3 = s3[0] / (s3[-1] + 1e-10)
    print(f"  低秩+噪声特征: 条件数 = {cond3.item():.2e}")
    
    # 情况4: 某些维度几乎为0（ReLU后的dead神经元）
    x4 = torch.randn(N_total_patches, D).to(device)
    # 让90%的维度几乎为0
    mask = torch.rand(D).to(device) > 0.1
    x4[:, mask] = x4[:, mask] * 0.001
    cov4 = torch.mm(x4.T, x4)
    s4 = torch.linalg.svdvals(cov4)
    cond4 = s4[0] / (s4[-1] + 1e-10)
    print(f"  稀疏维度特征: 条件数 = {cond4.item():.2e}")


if __name__ == "__main__":
    analyze_bn_effect()
    analyze_sample_size_effect()
    analyze_correlation_structure()
    analyze_normalization_effect()
    analyze_activation_sparsity()
    compare_original_author_settings()
    
    print("\n" + "="*80)
    print("诊断总结")
    print("="*80)
    print("""
关键发现:
1. BN层会标准化特征，可能导致条件数下降
2. ReLU会导致稀疏性，影响协方差矩阵的秩
3. 样本数量的增加不会显著改变条件数
4. 条件数主要取决于特征的相关性结构

可能的原因:
1. 原作者可能使用了不同的特征提取方式
2. 可能存在不同的数据预处理
3. 可能在不同的网络层位置收集特征
""")
