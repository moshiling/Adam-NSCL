#!/bin/bash
# 测试不同 svd_thres 值的影响
# 原因：我们的条件数(~40000)比原作者(~4B)小约10000倍
# 导致基向量保留比例72% vs 原作者的0.1%，投影几乎失效

cd /home/moshiling/Adam-NSCL-main
source ~/miniconda3/bin/activate torch118

# 创建输出目录
mkdir -p outputs_svd/thres_test

# 先做一个快速2-task测试来验证效果
SVD_THRES=1000

echo "=============================================="
echo "Testing svd_thres=${SVD_THRES} with 2 tasks"
echo "=============================================="

CUDA_VISIBLE_DEVICES=0 python -u main.py \
    --schedule 30 60 80 \
    --reg_coef 100 \
    --model_lr 1e-4 \
    --head_lr 1e-3 \
    --svd_lr 5e-5 \
    --bn_lr 5e-4 \
    --svd_thres ${SVD_THRES} \
    --model_weight_decay 5e-5 \
    --agent_type svd_based \
    --agent_name svd_based \
    --dataset CIFAR100 \
    --gpuid 0 \
    --repeat 1 \
    --model_optimizer Adam \
    --force_out_dim 0 \
    --first_split_size 10 \
    --other_split_size 10 \
    --batch_size 32 \
    --model_name resnet18 \
    --model_type resnet \
    2>&1 | tee outputs_svd/thres_test/thres_${SVD_THRES}_2task.log &

# 等待任务完成后会看到结果
echo "Running in background, check log: outputs_svd/thres_test/thres_${SVD_THRES}_2task.log"
