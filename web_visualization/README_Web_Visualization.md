# Mecanum Robot Navigation Web Visualization

## 🌟 功能概述

这是一个用于可视化Mecanum轮机器人导航过程的交互式Web界面，支持2D轨迹动画和3D MuJoCo渲染。

## 🎯 界面特性

### 当前环境 (无头环境)
- ✅ **2D轨迹动画**: 完整的机器人导航路径可视化
- ✅ **交互控制**: 播放/暂停/重置/逐帧导航
- ✅ **实时统计**: 距离、步数、成功状态显示
- ✅ **Episode导航**: 在多个测试回合间切换
- ✅ **响应式设计**: 适配各种屏幕尺寸

### 有显示器环境附加功能
- 🎮 **真实MuJoCo 3D渲染**: 小车倾翻等物理效果
- 📹 **动态3D观察**: 多角度视图控制
- 🖱️ **交互式相机**: 鼠标拖拽和滚轮缩放

## 🚀 使用方法

### 1. 生成可视化数据
```bash
# 基本Web可视化
python scripts/test_mecanum_navigation.py --model saved_models/mecanum_navigator/SAC_v2/v2_5.zip --episodes 3 --web_viz

# 自动启动Web服务器
python scripts/test_mecanum_navigation.py --model saved_models/mecanum_navigator/SAC_v2/v2_5.zip --episodes 3 --web_viz --serve_web
```

### 2. 启动Web服务器
```bash
# 方法1: 使用生成的启动脚本
python web_visualization/launch_server.py

# 方法2: 手动启动
cd web_visualization
python -m http.server 8080

# 方法3: 直接打开HTML文件
file:///path/to/web_visualization/navigation_visualization.html
```

### 3. 浏览器访问
打开浏览器访问: `http://localhost:8080`

## 🎮 操作指南

### 控制面板
- **▶️ 播放**: 开始动画播放
- **⏸️ 暂停**: 暂停动画
- **🔄 重置**: 重新开始当前episode
- **⬅️/➡️**: 切换到上一个/下一个episode

### 视图切换
- **3D View**: MuJoCo 3D渲染视图 (需要显示器环境)
- **Trajectory**: 2D轨迹视图 (在所有环境中可用)

### 统计信息
- **Distance to Goal**: 到目标距离
- **Steps**: 当前步数
- **Success**: 是否成功导航
- **Physics Check**: 物理稳定性状态

## 📁 文件结构

```
web_visualization/
├── navigation_visualization.html    # 主可视化界面
├── episode_*.json                   # 各episode导航数据
├── launch_server.py               # 便捷启动脚本
└── README_Web_Visualization.md     # 使用说明
```

## 🔧 技术实现

- **前端**: HTML5 Canvas + JavaScript ES6
- **数据格式**: JSON (导航轨迹 + MuJoCo图像)
- **图像编码**: Base64 (MuJoCo截图)
- **响应式**: CSS Grid + Flexbox
- **兼容性**: 现代浏览器支持

## ⚠️ 环境说明

### 无头环境 (当前)
- **状态**: 无显示器/X服务器
- **可用功能**: 2D轨迹可视化
- **限制**: 无法显示3D MuJoCo渲染

### 桌面环境
- **状态**: 有显示器/X服务器
- **可用功能**: 完整2D + 3D可视化
- **优势**: 真实的物理效果显示

## 🛠️ 故障排除

### 服务器无法启动
```bash
# 检查端口占用
lsof -i :8080

# 使用不同端口
python -m http.server 8081
```

### 3D视图不可用
- 确认在有显示器的环境中运行
- 检查DISPLAY环境变量: `echo $DISPLAY`
- 尝试设置: `export DISPLAY=:0`

### 浏览器兼容性
- 推荐: Chrome, Firefox, Safari, Edge
- 需要支持: HTML5 Canvas, ES6, CSS Grid

## 📊 数据格式

### Episode JSON结构
```json
{
  "episode": 1,
  "success": true,
  "tennis_ball": [x, y],
  "court_width": 8.23,
  "court_length": 11.885,
  "goal_tolerance": 0.5,
  "trajectory": [[x1,y1], [x2,y2], ...],
  "mujoco_images": [
    {
      "step": 10,
      "timestamp": 0.5,
      "image": "data:image/png;base64,..."
    }
  ]
}
```

## 🎯 最佳实践

1. **数据生成**: 使用 `--web_viz` 参数生成可视化数据
2. **服务器启动**: 使用 `--serve_web` 自动启动服务器
3. **环境选择**: 在桌面环境获得完整3D体验
4. **浏览器**: 使用现代浏览器获得最佳体验
5. **端口管理**: 注意端口占用，避免冲突

## 🤝 贡献

如需改进可视化功能，请修改:
- `scripts/test_mecanum_navigation.py`: 后端数据生成
- `web_visualization/navigation_visualization.html`: 前端界面
- `web_visualization/*.json`: 数据文件格式

---

**享受您的机器人导航可视化体验！** 🚀🤖
