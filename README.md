# Mecanum机器人导航 - Sim-to-Real强化学习项目

## 项目简介

本项目基于MuJoCo物理引擎，使用强化学习算法训练Mecanum轮小车完成网球导航任务。

<div align="center">
  <img src="navigation_plots/navigation_episode_1.png" width="600" alt="导航轨迹可视化">
</div>

<div align="center">
  <img src="https://github.com/Taoxu-unihannover/mujoco_mecanum/raw/master/images/mecanum_motion.gif" width="600" alt="mecanum小车">
</div>

### 核心功能

- **导航任务**: 训练小车自动导航到指定目标位置
- **GPU加速**: 支持RTX PRO 6000 Blackwell等高端GPU加速训练
- **Web可视化**: 提供浏览器端的2D轨迹可视化
- **多算法支持**: SAC、PPO、DDPG、TD3

---

## 环境配置

### 1. 创建conda环境

```bash
conda env create -f env-gpu.yaml  # GPU环境 (推荐)
# 或
conda env create -f env-cpu.yaml  # CPU环境
```

### 2. 激活环境

```bash
conda activate wtr-gpu  # GPU环境
# 或
conda activate wtr      # CPU环境
```

### 3. 验证环境

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

---

## 快速开始

### 1. 基础训练

```bash
# GPU训练 (推荐)
./train_gpu_accelerated_advanced.sh

# 或手动配置参数
export MODEL="SAC"
export BATCH_SIZE="2048"
export LEARNING_RATE="0.001"
export NET_ARCH="1024,1024"
export TOTAL_TIMESTEPS="50000"
./train_gpu_accelerated_advanced.sh
```

### 2. 测试已训练模型

```bash
# 标准测试 (10 episodes)
python scripts/test_mecanum_navigation.py --model saved_models/mecanum_navigator/SAC_vgpu_dynamic_001/vgpu_dynamic_001_9.zip --episodes 10

# GUI可视化测试 (3 episodes, 详细输出)
python scripts/test_mecanum_navigation.py --model test\v5_9.zip --episodes 3 --gui --verbose_gui

# windows GUI可视化测试 (3 episodes, 带延迟)
python scripts/test_mecanum_navigation.py --model test\v5_9.zip --episodes 3 --gui --delay 0.1
```

### 3. 继续训练

```bash
# 从已训练模型继续训练
python scripts/train_mecanum_navigator.py --model SAC --total_timesteps 50000 --version 5 --save_frequency 10 --resume --load_model saved_models/mecanum_navigator/SAC_vgpu_dynamic_001/vgpu_dynamic_001_9.zip
```

---

## 训练命令详解

### 核心脚本

| 脚本 | 说明 |
|------|------|
| `train_gpu_accelerated_advanced.sh` | 高级GPU加速训练，支持所有可调参数 |

### 常用参数

```bash
export MODEL="SAC"              # 算法: SAC, PPO, DDPG, TD3
export BATCH_SIZE="4096"        # 批大小 (RTX PRO 6000推荐2048-4096)
export LEARNING_RATE="0.001"    # 学习率 (范围: 0.0003-0.003)
export NET_ARCH="2048,2048,1024" # 网络架构
export BUFFER_SIZE="20000000"   # 经验缓冲区大小
export NCPUS="4"                # 并行环境数 (推荐2-4)
export TOTAL_TIMESTEPS="50000"  # 总训练步数
export VERSION="gpu_test_001"   # 实验版本号
```

### 推荐配置

| 场景 | 批大小 | 学习率 | 网络架构 | 预期加速 |
|------|--------|--------|----------|----------|
| 快速训练 | 2048 | 0.001 | 1024,1024 | 3-4x |
| 高性能训练 | 4096 | 0.001 | 2048,2048,1024 | 8-10x |
| 动态网球 | 4096 | 0.001 | 512,512 | 4-6x |

### 动态网球环境配置

```bash
export MODEL="SAC" \
  BATCH_SIZE="4096" \
  LEARNING_RATE="0.001" \
  NET_ARCH="512,512" \
  BUFFER_SIZE="20000000" \
  NCPUS="4" \
  TOTAL_TIMESTEPS="50000" \
  VERSION="gpu_dynamic_001" && \
./train_gpu_accelerated_advanced.sh
```

---

## Web可视化

### 生成可视化

```bash
# 生成Web可视化
python scripts/test_mecanum_navigation.py --model saved_models/mecanum_navigator/SAC_v2/v2_5.zip --episodes 3 --web_viz

# 生成并启动本地服务器
python scripts/test_mecanum_navigation.py --model saved_models/mecanum_navigator/SAC_v2/v2_5.zip --episodes 3 --web_viz --serve_web
```

### 访问方式

1. **直接打开**: `web_visualization/navigation_visualization.html`
2. **本地服务器**: `python -m http.server 8000 -d web_visualization`
3. **启动脚本**: `python web_visualization/launch_server.py`

### 可视化功能

- 播放/暂停/重置动画
- Episode切换
- 实时统计数据显示
- 2D轨迹动画

---

## GPU训练优化

### RTX PRO 6000 Blackwell配置

```bash
export MODEL="SAC"
export BATCH_SIZE="4096"
export LEARNING_RATE="0.001"
export NET_ARCH="2048,2048,1024"
export BUFFER_SIZE="20000000"
export NCPUS="4"
export TOTAL_TIMESTEPS="100000"
./train_gpu_accelerated_advanced.sh
```

### 并行环境配置

```bash
# 简单环境
export NCPUS="8"

# Mecanum导航 (推荐)
export NCPUS="4"

# 复杂环境
export NCPUS="2"
```

### 性能对比

| 配置 | 2000x2000矩阵乘法 | 相对性能 |
|------|-------------------|----------|
| CPU | ~0.300秒 | 1x |
| GPU (RTX PRO 6000) | ~0.007秒 | **43x** |

---

## 常见问题

### 显存不足

```bash
# 减少批大小
export BATCH_SIZE="2048"

# 减小网络大小
export NET_ARCH="512,512"
```

### 训练不稳定

```bash
# 降低学习率
export LEARNING_RATE="0.0003"

# 增加批大小
export BATCH_SIZE="4096"
```

### 速度太慢

```bash
# 增加并行环境
export NCPUS="6"

# 增大批大小
export BATCH_SIZE="4096"
```

### 启动Web可视化失败

```bash
# 方法1: 直接打开文件
file:///path/to/web_visualization/navigation_visualization.html

# 方法2: 启动本地服务器
cd web_visualization
python -m http.server 8000
```

---

## 项目结构

```
sim-to-real-main/
├── scripts/                      # 核心脚本
│   ├── train_mecanum_navigator.py
│   ├── test_mecanum_navigation.py
│   └── envs/mecanum_navigator/   # 环境定义
├── saved_models/                 # 训练模型
├── navigation_plots/             # 训练结果图表
├── web_visualization/            # Web可视化
├── train_gpu_accelerated_advanced.sh
├── routine                       # 常用命令集合
└── env-gpu.yaml                  # GPU环境配置
```

---

## 监控训练

### TensorBoard

```bash
tensorboard --logdir ./runs/
```

### 查看显存

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

---

**最后更新**: 2026年1月31日