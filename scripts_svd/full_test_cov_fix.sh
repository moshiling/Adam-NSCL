#!/bin/bash
# 完整测试：使用原作者参数 + cov_batches=1

cd /home/moshiling/Adam-NSCL-main
source ~/miniconda3/bin/activate torch118

echo "=========================================="
echo "完整测试: cov_batches=1, svd_thres=10.0"
echo "=========================================="

OUTDIR=outputs_svd/cov_fix_test
mkdir -p $OUTDIR

CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --gpuid 0 \
    --repeat 1 \
    --model_optimizer Adam \
    --force_out_dim 0 \
    --first_split_size 10 \
    --other_split_size 10 \
    --schedule 30 60 80 \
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
    2>&1 | tee ${OUTDIR}/cov_batches_1_svdthres_10.log
