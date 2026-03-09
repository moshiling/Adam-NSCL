#!/usr/bin/env bash
# 优化配置 - 尝试提升精度
GPUID=0
REPEAT=1

OUTDIR=outputs_svd/rehearsal/cifar100-10-tuned
mkdir -p $OUTDIR

python -u main.py \
    --schedule 30 60 80 \
    --reg_coef 150 \
    --model_lr 1e-4 \
    --head_lr 1e-3 \
    --svd_lr 5e-5 \
    --bn_lr 5e-4 \
    --svd_thres 8 \
    --model_weight_decay 5e-5 \
    --agent_type svd_based \
    --agent_name svd_based \
    --dataset CIFAR100 \
    --gpuid $GPUID \
    --repeat $REPEAT \
    --model_optimizer Adam \
    --force_out_dim 0 \
    --first_split_size 10 \
    --other_split_size 10 \
    --batch_size 32 \
    --model_name resnet18 \
    --model_type resnet \
    | tee ${OUTDIR}/tuned_regcoef150_svdthres8.log
