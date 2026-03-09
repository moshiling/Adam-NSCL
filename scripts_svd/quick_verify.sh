#!/usr/bin/env bash
# 快速验证脚本 - 只运行前 2 个 Task 来验证 SVD 投影是否工作
GPUID=0
REPEAT=1

OUTDIR=outputs_svd/quick_verify
mkdir -p $OUTDIR

echo "========================================"
echo "Quick verification: 2 tasks only"
echo "If you see 'reserving basis X/Y' after Task 1, the fix works!"
echo "========================================"

python -u main.py \
    --schedule 20 40 50 \
    --reg_coef 100 \
    --model_lr 1e-4 \
    --head_lr 1e-3 \
    --svd_lr 5e-5 \
    --bn_lr 5e-4 \
    --svd_thres 10 \
    --model_weight_decay 5e-5 \
    --agent_type svd_based \
    --agent_name svd_based \
    --dataset CIFAR100 \
    --gpuid $GPUID \
    --repeat $REPEAT \
    --model_optimizer Adam \
    --force_out_dim 0 \
    --first_split_size 50 \
    --other_split_size 50 \
    --batch_size 32 \
    --model_name resnet18 \
    --model_type resnet \
    | tee ${OUTDIR}/quick_verify_2tasks.log
