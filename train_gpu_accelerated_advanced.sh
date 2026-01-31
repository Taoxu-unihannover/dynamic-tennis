#!/bin/bash

# 高级GPU加速训练脚本 - RTX PRO 6000 Blackwell Server Edition完全优化
# 默认参数为GPU优化前的原始值，注释中标注GPU优化后的参数值

set -e  # 遇到错误立即退出

# ===========================================
# 配置参数 (所有可调整的超参数)
# ===========================================

# 基础配置
MODEL="${MODEL:-SAC}"                    # 算法: SAC, PPO, DDPG, TD3
VERSION="${VERSION:-0}"     # 实验版本号 - 原始默认值"0"，GPU优化后: "1"
SEED="${SEED:-42}"                        # 随机种子

# 学习参数 (GPU优化前的原始默认值)
LEARNING_RATE="${LEARNING_RATE:-0.0003}"   # 学习率 (SAC/DDPG/TD3/PPO) - 原始3e-4，GPU优化后: 0.001
BATCH_SIZE="${BATCH_SIZE:-256}"         # 批大小 - 原始256，GPU优化后: 4096
BUFFER_SIZE="${BUFFER_SIZE:-2000000}"   # 经验缓冲区 - 原始200万，GPU优化后: 2000万

# 网络架构 (GPU优化前的原始配置)
NET_ARCH="${NET_ARCH:-512,512}"   # 网络结构 - 原始512x512，GPU优化后: 2048,2048,1024

# SAC特定参数
ENT_COEF="${ENT_COEF:-auto}"             # 熵系数 (auto或数值)
TARGET_UPDATE_INTERVAL="${TARGET_UPDATE_INTERVAL:-1}"  # 目标网络更新间隔 - 原始1，GPU优化后: 2

# 通用RL参数
GAMMA="${GAMMA:-0.99}"                   # 折扣因子
TAU="${TAU:-0.005}"                       # 软更新系数 - 原始0.005，GPU优化后: 0.01

# 训练配置 (GPU优化前的原始设置)
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-10000}"  # 单次迭代时间步数 - 原始10000，GPU优化后: 50000
SAVE_FREQUENCY="${SAVE_FREQUENCY:-10}"        # 保存频率 - 原始50，GPU优化后: 10，加速模式: 5
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-2000}" # 每episode最大步数

# 并行和硬件配置
NCPUS="${NCPUS:-4}"                      # 并行环境数 (推荐2-6，测试结果最优)
GPU_ID="${GPU_ID:-0}"                    # GPU设备ID

# 优化选项
GRADIENT_CLIPPING="${GRADIENT_CLIPPING:-1.0}"  # 梯度裁剪
USE_MIXED_PRECISION="${USE_MIXED_PRECISION:-false}"  # 混合精度训练

# 调试和监控
VERBOSE="${VERBOSE:-1}"                  # 日志详细程度
ENABLE_GUI="${ENABLE_GUI:-false}"        # 启用GUI可视化
GUI_FREQUENCY="${GUI_FREQUENCY:-20}"     # GUI显示频率

# ===========================================
# 环境设置和优化
# ===========================================

# GPU优化设置
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512,garbage_collection_threshold:0.8"
export TORCH_USE_CUDA_DSA=1  # 启用设备端断言

# 如果启用混合精度
if [ "$USE_MIXED_PRECISION" = "true" ]; then
    export TORCH_CUDNN_V8_API_ENABLED=1
    echo "启用混合精度训练"
fi

# ===========================================
# 训练执行
# ===========================================

echo "==========================================="
echo "🚀 高级GPU加速训练启动"
echo "==========================================="
echo "GPU: RTX PRO 6000 Blackwell Server Edition"
echo "算法: $MODEL"
echo "学习率: $LEARNING_RATE (原始: 0.0003, GPU优化: 0.001)"
echo "批大小: $BATCH_SIZE (原始: 256, GPU优化: 4096)"
echo "缓冲区: $BUFFER_SIZE (原始: 2000000, GPU优化: 20000000)"
echo "网络架构: $NET_ARCH (原始: 512,512, GPU优化: 2048,2048,1024)"
echo "并行环境: $NCPUS (推荐: 4)"
echo "混合精度: $USE_MIXED_PRECISION"
echo "==========================================="

# 构建训练命令
TRAIN_CMD="python scripts/train_mecanum_navigator.py \
    --model $MODEL \
    --version $VERSION \
    --learning_rate $LEARNING_RATE \
    --batch_size $BATCH_SIZE \
    --buffer_size $BUFFER_SIZE \
    --net_arch $NET_ARCH \
    --gamma $GAMMA \
    --tau $TAU \
    --total_timesteps $TOTAL_TIMESTEPS \
    --save_frequency $SAVE_FREQUENCY \
    --max_episode_steps $MAX_EPISODE_STEPS"

# SAC特定参数
if [ "$MODEL" = "SAC" ]; then
    TRAIN_CMD="$TRAIN_CMD \
        --target_update_interval $TARGET_UPDATE_INTERVAL"
fi

# 梯度裁剪
if [ "$GRADIENT_CLIPPING" != "none" ]; then
    TRAIN_CMD="$TRAIN_CMD \
        --gradient_clipping $GRADIENT_CLIPPING"
fi

# GUI选项
if [ "$ENABLE_GUI" = "true" ]; then
    TRAIN_CMD="$TRAIN_CMD \
        --gui \
        --gui_frequency $GUI_FREQUENCY"
fi

# 显示完整命令
echo "执行命令:"
echo "$TRAIN_CMD"
echo ""

# 记录开始时间
START_TIME=$(date +%s)

# 执行训练
echo "开始训练: $(date)"
eval $TRAIN_CMD

# 记录结束时间
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "==========================================="
echo "✅ 训练完成!"
echo "总耗时: $DURATION 秒"
echo "平均速度: $((TOTAL_TIMESTEPS * SAVE_FREQUENCY / DURATION)) steps/sec"
echo "模型位置: ./saved_models/mecanum_navigator/${MODEL}_${VERSION}/"
echo "==========================================="

# 可选: 发送通知 (如果安装了notify-send)
# if command -v notify-send &> /dev/null; then
#     notify-send "训练完成" "模型已保存到: ./saved_models/mecanum_navigator/${MODEL}_${VERSION}/"
# fi
