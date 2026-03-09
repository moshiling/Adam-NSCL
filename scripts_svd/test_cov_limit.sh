#!/bin/bash
# 快速验证：限制协方差batch数后的条件数是否正确

cd /home/moshiling/Adam-NSCL-main
source ~/miniconda3/bin/activate torch118

echo "=========================================="
echo "测试: 限制协方差batch数 = 1"
echo "=========================================="

# 使用原始脚本的参数，只改变cov_batches
CUDA_VISIBLE_DEVICES=0 python main.py \
    --gpuid 0 \
    --repeat 1 \
    --model_optimizer Adam \
    --force_out_dim 0 \
    --first_split_size 10 \
    --other_split_size 10 \
    --schedule 2 \
    --batch_size 32 \
    --model_name resnet18 \
    --model_type resnet \
    --model_lr 1e-4 \
    --head_lr 1e-3 \
    --svd_lr 5e-5 \
    --bn_lr 5e-4 \
    --model_weight_decay 5e-5 \
    --svd_thres 10.0 \
    --reg_coef 100 \
    --agent_type svd_based \
    --agent_name svd_based \
    --dataset CIFAR100 \
    --dataroot data/ \
    --cov_batches 1 \
    2>&1 | head -200
