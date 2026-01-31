#!/usr/bin/env python3
"""
Test trained Mecanum navigation policy for tennis ball navigation with enhanced graphical visualization

Usage:
    # Test without GUI (fast, for verification)
    python test_mecanum_navigation.py --episodes 5

    # Test with GUI visualization (shows real-time robot movement to tennis ball)
    python test_mecanum_navigation.py --episodes 3 --gui --delay 0.1

    # Custom model path with verbose GUI info
    python test_mecanum_navigation.py --model ./saved_models/mecanum_navigator/SAC_v0/v0_0.zip --gui --verbose_gui

Arguments:
    --model: Path to trained model file (default: ./saved_models/mecanum_navigator/SAC_v1/v1_9.zip)
    --episodes: Number of test episodes (default: 5)
    --max_steps: Maximum steps per episode (default: 2000)
    --gui: Enable graphical user interface with real-time 3D visualization
    --delay: Delay between steps in GUI mode (default: 0.05 seconds)
    --verbose_gui: Enable detailed GUI information display during testing
    --web_viz: Enable web-based visualization (HTML5 animation)
    --serve_web: Start local web server after creating visualization

Visualization Options:
    • GUI Mode: Real-time 3D visualization (requires display environment)
    • Web Visualization: Interactive HTML5 animation in browser
    • Trajectory Plots: Static PNG plots (fallback option)

GUI Features:
    • Real-time 3D visualization of robot navigation
    • Tennis ball target position display
    • Live distance and position updates
    • Episode-by-episode progress tracking
    • Interactive camera controls (drag to rotate, scroll to zoom)
    • Automatic fallback to trajectory plots if GUI fails

Web Visualization Features:
    • Interactive animation controls (play/pause/reset)
    • Real-time distance and step tracking
    • Episode navigation with progress indicators
    • Responsive design with modern UI
    • Automatic browser opening with local server
"""

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC, DDPG
import numpy as np
import time
import os
import argparse
from gymnasium.envs.registration import register
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
import webbrowser
import threading
import http.server
import socketserver
import base64
from io import BytesIO

# Import Xvfb wrapper for headless GUI support
try:
    from xvfbwrapper import Xvfb
    XVFB_AVAILABLE = True
except ImportError:
    XVFB_AVAILABLE = False
    print("Warning: xvfbwrapper not available. GUI mode may not work in headless environments.")

import subprocess

import mujoco
import mujoco.viewer

def start_xvfb(display_num=99):
    """Start Xvfb virtual display using subprocess"""
    try:
        cmd = ['Xvfb', f':{display_num}', '-screen', '0', '1280x720x24']
        print(f"📺 Starting Xvfb with command: {' '.join(cmd)}")
        process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)  # Wait for Xvfb to start

        if process.poll() is None:
            print(f"✅ Xvfb started successfully (PID: {process.pid})")
            os.environ['DISPLAY'] = f':{display_num}'
            return process
        else:
            raise Exception("Xvfb process exited immediately")
    except Exception as e:
        print(f"❌ Failed to start Xvfb: {e}")
        return None

def setup_graphics_backend(gl_backend=None):
    """Setup graphics backend for MuJoCo rendering"""
    if gl_backend:
        # User specified a specific backend
        try:
            os.environ['MUJOCO_GL'] = gl_backend
            print(f"🎨 强制使用指定图形后端: {gl_backend}")
            return True
        except Exception as e:
            print(f"⚠️ 无法设置指定的图形后端 {gl_backend}: {e}")
            return False

    # Auto-detect best backend for headless environments
    backends_tried = []
    preferred_backends = ['osmesa', 'egl', 'glfw']  # osmesa is most reliable for headless

    for backend in preferred_backends:
        try:
            os.environ['MUJOCO_GL'] = backend
            backends_tried.append(f"{backend}✓")
            print(f"🎨 自动选择图形后端: {backend}")
            return True
        except Exception as e:
            backends_tried.append(f"{backend}✗({str(e)[:20]})")
            continue

    print(f"⚠️ 警告: 所有图形后端设置失败: {backends_tried}")
    print("GUI模式可能无法正常工作")
    return False

def create_navigation_plot(robot_positions, tennis_ball_pos, tennis_ball_positions=None, success=False, episode_num=1, env=None, save_path="navigation_plot.png"):
    """
    创建导航过程的可视化图像

    Args:
        robot_positions: 机器人位置历史 [(x, y), ...]
        tennis_ball_pos: 网球最终位置 (x, y)
        tennis_ball_positions: 网球位置历史 [(x, y), ...] - 用于绘制网球轨迹
        success: 是否成功导航
        episode_num: 集数
        env: 环境对象，用于获取配置参数
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # 从环境配置获取网球场尺寸（确保与训练环境一致）
    if env is not None:
        court_length = env.unwrapped.config["navigation"].get("court_length", 11.885)
        court_width = env.unwrapped.config["navigation"].get("court_width", 8.23)
    else:
        # 默认值：单打半场尺寸
        court_length = 11.885  # 网球场半场长度
        court_width = 8.23     # 网球场宽度

    # 设置坐标轴范围（基于网球场尺寸，确保完整显示网球场）
    margin = 1.0  # 添加边距
    ax.set_xlim(-court_length/2 - margin, court_length/2 + margin)
    ax.set_ylim(-court_width/2 - margin, court_width/2 + margin)

    # 绘制网球场边界（单打半场 - 现在使用半场尺寸）
    court = patches.Rectangle((-court_length/2, -court_width/2),
                             court_length, court_width,
                             linewidth=2, edgecolor='green', facecolor='lightgreen', alpha=0.3)
    ax.add_patch(court)

    # 绘制网球轨迹
    if tennis_ball_positions:
        # 绘制网球移动轨迹
        ball_positions = np.array(tennis_ball_positions)
        ax.plot(ball_positions[:, 0], ball_positions[:, 1], 'orange', linewidth=3, alpha=0.8,
                linestyle='--', label='Tennis Ball Path')

        # 绘制网球轨迹上的点（每隔几个点画一个）
        for i in range(0, len(ball_positions), max(1, len(ball_positions)//10)):
            alpha = 0.3 + 0.7 * (i / len(ball_positions))  # 时间越晚透明度越高
            ax.scatter(ball_positions[i, 0], ball_positions[i, 1], c='orange',
                      s=30, alpha=alpha, marker='o')

    # 绘制网球最终位置
    ax.scatter(tennis_ball_pos[0], tennis_ball_pos[1], c='yellow', s=200,
              marker='o', edgecolors='black', linewidth=2, label='Tennis Ball Final')

    # 绘制机器人轨迹
    if robot_positions:
        positions = np.array(robot_positions)
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, alpha=0.7, label='Robot Path')
        ax.scatter(positions[0, 0], positions[0, 1], c='blue', s=100, marker='s', label='Start')
        ax.scatter(positions[-1, 0], positions[-1, 1], c='red' if not success else 'green',
                  s=100, marker='o', label='End')

        # 绘制机器人朝向（简单箭头）
        if len(positions) > 1:
            # 计算最后两个位置的方向
            dx = positions[-1, 0] - positions[-2, 0]
            dy = positions[-1, 1] - positions[-2, 1]
            ax.arrow(positions[-1, 0], positions[-1, 1], dx*0.1, dy*0.1,
                    head_width=0.2, head_length=0.2, fc='red', ec='red', alpha=0.7)

    # 设置标题和标签
    status = "SUCCESS" if success else "FAILED"
    color = "green" if success else "red"
    ax.set_title(f'Mecanum Robot Navigation - Episode {episode_num} ({status})\nMoving Tennis Ball - Half Court: {court_length:.1f}m × {court_width:.1f}m',
                fontsize=12, fontweight='bold', color=color)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 设置坐标轴比例相等
    ax.set_aspect('equal')

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Navigation plot saved to: {save_path}")

def capture_mujoco_screenshot(model, data, width=640, height=480):
    """Capture a screenshot from MuJoCo scene and return as base64 string"""
    try:
        # Check if we're in a headless environment
        display_var = os.environ.get('DISPLAY', '')
        if not display_var or not display_var.startswith(':'):
            # Headless environment - cannot capture screenshots
            return None

        # Check if PIL is available
        try:
            from PIL import Image
        except ImportError:
            print("⚠️ PIL not available, cannot capture screenshots")
            return None

        import mujoco.renderer

        print(f"🎥 Attempting to capture screenshot ({width}x{height})...")

        # Create renderer
        renderer = mujoco.renderer.Renderer(model, width=width, height=height)
        print("✅ Renderer created")

        # Set camera to a good viewpoint
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat = [0, 0, 0.5]  # Look at center
        camera.distance = 8.0
        camera.azimuth = 135
        camera.elevation = -20

        # Create scene and context
        scene = mujoco.MjvScene(model, maxgeom=1000)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        print("✅ Scene and context created")

        # Update scene
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), mujoco.MjvPerturb(),
                              camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        print("✅ Scene updated")

        # Render to RGB array
        renderer.update_scene(data, camera)
        rgb_array = renderer.render()
        print(f"✅ Rendered image: {rgb_array.shape}")

        # Convert to PIL Image
        import numpy as np
        rgb_uint8 = (rgb_array * 255).astype(np.uint8)
        img = Image.fromarray(rgb_uint8)
        print("✅ Converted to PIL Image")

        # Save to bytes buffer
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        print("✅ Encoded to base64")

        # Cleanup
        try:
            renderer.close()
            context.free()
        except:
            pass  # Ignore cleanup errors

        return f"data:image/png;base64,{img_base64}"

    except Exception as e:
        print(f"⚠️ Screenshot capture failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def save_navigation_data(robot_positions, tennis_ball_pos, episode_num, success, env, mujoco_images=None, save_dir="web_viz_data"):
    """Save navigation data for web visualization"""
    os.makedirs(save_dir, exist_ok=True)

    # Prepare data for web visualization (convert numpy types to Python types)
    data = {
        "episode": int(episode_num),
        "success": bool(success),  # Convert numpy bool to Python bool
        "tennis_ball": [float(tennis_ball_pos[0]), float(tennis_ball_pos[1])],
        "court_width": float(env.unwrapped.config["navigation"].get("court_width", 8.23)),
        "court_length": float(env.unwrapped.config["navigation"].get("court_length", 11.885)),
        "goal_tolerance": float(env.unwrapped.config["navigation"].get("goal_tolerance", 0.5)),
        "trajectory": [],
        "mujoco_images": mujoco_images or []  # Add MuJoCo rendered images
    }

    # Add trajectory data (convert numpy arrays to lists)
    for pos in robot_positions:
        data["trajectory"].append([float(pos[0]), float(pos[1])])

    # Save to JSON file
    json_file = os.path.join(save_dir, f"episode_{episode_num}.json")
    with open(json_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"Navigation data saved to: {json_file}")
    if mujoco_images and len(mujoco_images) > 0:
        print(f"MuJoCo images captured: {len(mujoco_images)} frames")
    else:
        print(f"MuJoCo images: 0 frames (无头环境或图像捕获失败)")
    return json_file

def create_web_visualization(save_dir="web_viz_data"):
    """Create HTML file for web-based navigation visualization"""
    html_content = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mecanum Robot Navigation - MuJoCo 3D Visualization</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            padding: 20px;
            backdrop-filter: blur(10px);
        }
        h1 {
            text-align: center;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .visualization-container {
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
        }
        .mujoco-view {
            flex: 2;
            background: rgba(0, 0, 0, 0.3);
            border-radius: 10px;
            padding: 15px;
            text-align: center;
        }
        .trajectory-view {
            flex: 1;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            padding: 15px;
        }
        .controls {
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        button {
            background: #4CAF50;
            border: none;
            color: white;
            padding: 12px 24px;
            text-align: center;
            text-decoration: none;
            display: inline-block;
            font-size: 16px;
            margin: 4px 2px;
            cursor: pointer;
            border-radius: 8px;
            transition: background 0.3s;
        }
        button:hover {
            background: #45a049;
        }
        button:disabled {
            background: #cccccc;
            cursor: not-allowed;
        }
        button.active {
            background: #2196F3;
        }
        .info {
            text-align: center;
            margin-bottom: 20px;
            font-size: 18px;
        }
        #mujocoImage {
            max-width: 100%;
            max-height: 500px;
            border: 3px solid white;
            border-radius: 10px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        }
        #trajectoryCanvas {
            width: 100%;
            max-width: 400px;
            border: 2px solid white;
            border-radius: 8px;
            background: #2c3e50;
        }
        .stats {
            display: flex;
            justify-content: space-around;
            margin-top: 20px;
            flex-wrap: wrap;
        }
        .stat-item {
            background: rgba(255, 255, 255, 0.2);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            min-width: 120px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #ffd700;
        }
        .progress-bar {
            width: 100%;
            height: 20px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #4CAF50, #45a049);
            width: 0%;
            transition: width 0.3s;
        }
        .view-toggle {
            display: flex;
            justify-content: center;
            gap: 10px;
            margin-bottom: 15px;
        }
        .view-toggle button {
            padding: 8px 16px;
            font-size: 14px;
        }
        .image-info {
            margin-top: 10px;
            font-size: 14px;
            color: #ddd;
        }
        .no-images {
            padding: 40px;
            text-align: center;
            color: #ccc;
            font-style: italic;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            padding: 20px;
            backdrop-filter: blur(10px);
        }
        h1 {
            text-align: center;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .controls {
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }
        button {
            background: #4CAF50;
            border: none;
            color: white;
            padding: 12px 24px;
            text-align: center;
            text-decoration: none;
            display: inline-block;
            font-size: 16px;
            margin: 4px 2px;
            cursor: pointer;
            border-radius: 8px;
            transition: background 0.3s;
        }
        button:hover {
            background: #45a049;
        }
        button:disabled {
            background: #cccccc;
            cursor: not-allowed;
        }
        .info {
            text-align: center;
            margin-bottom: 20px;
            font-size: 18px;
        }
        canvas {
            display: block;
            margin: 0 auto;
            border: 3px solid white;
            border-radius: 10px;
            background: #2c3e50;
        }
        .stats {
            display: flex;
            justify-content: space-around;
            margin-top: 20px;
            flex-wrap: wrap;
        }
        .stat-item {
            background: rgba(255, 255, 255, 0.2);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            min-width: 120px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #ffd700;
        }
        .progress-bar {
            width: 100%;
            height: 20px;
            background: rgba(255, 255, 255, 0.2);
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #4CAF50, #45a049);
            width: 0%;
            transition: width 0.3s;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Mecanum Robot Navigation - MuJoCo 3D Visualization</h1>
        <div style="background: rgba(255, 255, 255, 0.9); color: #333; padding: 10px; border-radius: 8px; margin-bottom: 20px; text-align: center;">
            <strong>ℹ️ 环境状态:</strong> 无头环境 (Headless) |
            <strong>📊 可用视图:</strong> 2D轨迹动画 |
            <strong>🎮 3D视图:</strong> 需要显示器环境
        </div>

        <div class="controls">
            <button id="prevEpisodeBtn">⬅️ Previous Episode</button>
            <button id="playPauseBtn">▶️ Play</button>
            <button id="nextEpisodeBtn">Next Episode ➡️</button>
            <button id="resetBtn">🔄 Reset</button>
        </div>

        <div class="info">
            <div id="episodeInfo">Episode: <span id="currentEpisode">1</span> | Status: <span id="status">Loading...</span></div>
            <div class="progress-bar">
                <div class="progress-fill" id="progressBar"></div>
            </div>
        </div>

        <div class="visualization-container">
            <div class="mujoco-view">
                <h3>🎮 MuJoCo 3D Simulation</h3>
                <div class="view-toggle">
                    <button id="mujocoViewBtn" class="active">3D View</button>
                    <button id="trajectoryViewBtn">Trajectory</button>
                </div>
                <div id="mujocoContainer">
                    <img id="mujocoImage" src="" alt="MuJoCo 3D View" style="display: none;">
                    <div id="noImagesMsg" class="no-images">
                        <h3>🎮 MuJoCo 3D视图不可用</h3>
                        <p>原因：在无头环境中无法捕获真实的3D物理渲染</p>
                        <p>💡 <strong>解决方案：</strong></p>
                        <ul style="text-align: left; display: inline-block;">
                            <li>在有显示器/桌面的环境中运行测试</li>
                            <li>确保设置了DISPLAY环境变量</li>
                            <li>使用命令: <code>export DISPLAY=:0</code> (如果有X服务器)</li>
                        </ul>
                        <p><em>当前显示的是2D轨迹视图，切换到"Trajectory"选项卡查看</em></p>
                    </div>
                </div>
                <div class="image-info">
                    Frame: <span id="currentFrame">0</span> | Time: <span id="currentTime">0.00s</span>
                </div>
            </div>

            <div class="trajectory-view">
                <h3>📊 2D Trajectory View</h3>
                <canvas id="trajectoryCanvas" width="400" height="300"></canvas>
                <div class="image-info" style="text-align: center; margin-top: 10px;">
                    2D trajectory overview
                </div>
            </div>
        </div>

        <div class="stats">
            <div class="stat-item">
                <div>Distance to Goal</div>
                <div class="stat-value" id="distance">0.00m</div>
            </div>
            <div class="stat-item">
                <div>Steps</div>
                <div class="stat-value" id="steps">0</div>
            </div>
            <div class="stat-item">
                <div>Success</div>
                <div class="stat-value" id="success">No</div>
            </div>
            <div class="stat-item">
                <div>Physics Check</div>
                <div class="stat-value" id="physicsStatus">✅ Stable</div>
            </div>
        </div>
    </div>

    <script>
        class NavigationVisualizer {
            constructor() {
                this.mujocoImage = document.getElementById('mujocoImage');
                this.trajectoryCanvas = document.getElementById('trajectoryCanvas');
                this.ctx = this.trajectoryCanvas.getContext('2d');
                this.episodeData = null;
                this.currentFrame = 0;
                this.isPlaying = false;
                this.animationSpeed = 200; // ms between frames
                this.animationTimer = null;
                this.currentView = 'mujoco'; // 'mujoco' or 'trajectory'

                // Court dimensions (will be updated from data)
                this.courtLength = 11.885;
                this.courtWidth = 8.23;
                this.scale = 30; // pixels per meter for trajectory view
                this.offsetX = this.trajectoryCanvas.width / 2;
                this.offsetY = this.trajectoryCanvas.height / 2;

                this.bindEvents();
                this.loadEpisodes();
            }

            bindEvents() {
                document.getElementById('playPauseBtn').addEventListener('click', () => this.togglePlay());
                document.getElementById('nextEpisodeBtn').addEventListener('click', () => this.nextEpisode());
                document.getElementById('prevEpisodeBtn').addEventListener('click', () => this.prevEpisode());
                document.getElementById('resetBtn').addEventListener('click', () => this.reset());
                document.getElementById('mujocoViewBtn').addEventListener('click', () => this.switchView('mujoco'));
                document.getElementById('trajectoryViewBtn').addEventListener('click', () => this.switchView('trajectory'));
            }

            async loadEpisodes() {
                try {
                    // Load all episode files
                    const response = await fetch('episodes.json');
                    const episodeList = await response.json();
                    this.episodes = episodeList;
                    this.currentEpisodeIndex = 0;
                    await this.loadEpisode(0);
                } catch (error) {
                    console.error('Failed to load episodes:', error);
                    // Try to load episode 1 directly
                    await this.loadEpisode(1);
                }
            }

            async loadEpisode(episodeNum) {
                try {
                    const response = await fetch(`episode_${episodeNum}.json`);
                    this.episodeData = await response.json();
                    this.currentEpisodeIndex = episodeNum - 1;
                    this.reset();

                    // Auto-switch to MuJoCo view if images are available
                    const hasImages = this.episodeData.mujoco_images && this.episodeData.mujoco_images.length > 0;
                    this.switchView(hasImages ? 'mujoco' : 'trajectory');

                    this.updateUI();
                    document.getElementById('currentEpisode').textContent = episodeNum;
                } catch (error) {
                    console.error(`Failed to load episode ${episodeNum}:`, error);
                    document.getElementById('status').textContent = 'Error loading data';
                }
            }

            switchView(view) {
                this.currentView = view;
                document.getElementById('mujocoViewBtn').classList.toggle('active', view === 'mujoco');
                document.getElementById('trajectoryViewBtn').classList.toggle('active', view === 'trajectory');

                const mujocoContainer = document.getElementById('mujocoContainer');
                const mujocoImage = document.getElementById('mujocoImage');
                const noImagesMsg = document.getElementById('noImagesMsg');

                if (view === 'mujoco') {
                    mujocoContainer.style.display = 'block';
                    this.trajectoryCanvas.style.display = 'none';
                    this.updateMujocoDisplay();
                } else {
                    mujocoContainer.style.display = 'none';
                    this.trajectoryCanvas.style.display = 'block';
                    this.drawTrajectory();
                }
            }

            nextEpisode() {
                if (!this.episodes || this.currentEpisodeIndex >= this.episodes.length - 1) return;
                this.loadEpisode(this.currentEpisodeIndex + 2); // +2 because episodes are 1-indexed
            }

            prevEpisode() {
                if (!this.episodes || this.currentEpisodeIndex <= 0) return;
                this.loadEpisode(this.currentEpisodeIndex); // episodes are 1-indexed
            }

            updateUI() {
                if (!this.episodeData) return;

                const data = this.episodeData;
                document.getElementById('status').textContent = data.success ? '✅ Success' : '❌ Failed';
                document.getElementById('success').textContent = data.success ? 'Yes' : 'No';

                // Update court dimensions
                this.courtLength = data.court_length;
                this.courtWidth = data.court_width;

                    // Check if we have MuJoCo images
                    const hasImages = data.mujoco_images && data.mujoco_images.length > 0;
                    const mujocoBtn = document.getElementById('mujocoViewBtn');
                    const trajectoryBtn = document.getElementById('trajectoryViewBtn');

                    if (hasImages) {
                        mujocoBtn.disabled = false;
                        mujocoBtn.textContent = '3D View ✅';
                        mujocoBtn.title = '真实的MuJoCo 3D渲染视图';
                        if (this.currentView === 'mujoco') {
                            mujocoBtn.classList.add('active');
                            trajectoryBtn.classList.remove('active');
                        }
                    } else {
                        mujocoBtn.disabled = true;
                        mujocoBtn.textContent = '3D View ❌';
                        mujocoBtn.title = '在无头环境中不可用 - 请在有显示器的环境中运行';
                        trajectoryBtn.classList.add('active');
                        mujocoBtn.classList.remove('active');
                        this.switchView('trajectory');

                        // 显示提示消息
                        setTimeout(() => {
                            alert('MuJoCo 3D视图不可用\\n\\n原因：在无头环境中无法捕获3D渲染\\n\\n当前显示2D轨迹视图，您可以：\\n• 使用播放控制查看动画\\n• 切换不同episode\\n• 查看实时统计信息');
                        }, 1000);
                    }
            }

            reset() {
                this.currentFrame = 0;
                this.updateDisplay();
            }

            updateMujocoDisplay() {
                if (!this.episodeData || !this.episodeData.mujoco_images) return;

                const images = this.episodeData.mujoco_images;
                if (images.length === 0) return;

                // Find the closest image to current frame
                const targetStep = Math.floor(this.currentFrame / 5); // Map frames to steps
                let closestImage = null;
                let minDiff = Infinity;

                for (const image of images) {
                    const diff = Math.abs(image.step - targetStep);
                    if (diff < minDiff) {
                        minDiff = diff;
                        closestImage = image;
                    }
                }

                if (closestImage) {
                    this.mujocoImage.src = closestImage.image;
                    this.mujocoImage.style.display = 'block';
                    document.getElementById('noImagesMsg').style.display = 'none';
                    document.getElementById('currentFrame').textContent = closestImage.step;
                    document.getElementById('currentTime').textContent = closestImage.timestamp.toFixed(2) + 's';
                }
            }

            togglePlay() {
                if (this.isPlaying) {
                    this.pause();
                } else {
                    this.play();
                }
            }

            play() {
                if (!this.episodeData || this.isPlaying) return;

                this.isPlaying = true;
                document.getElementById('playPauseBtn').textContent = '⏸️ Pause';
                this.animate();
            }

            pause() {
                this.isPlaying = false;
                document.getElementById('playPauseBtn').textContent = '▶️ Play';
                if (this.animationTimer) {
                    clearTimeout(this.animationTimer);
                    this.animationTimer = null;
                }
            }

            animate() {
                if (!this.isPlaying || !this.episodeData) return;

                this.nextFrame();

                // Continue animation based on available data
                const maxFrames = this.currentView === 'mujoco' ?
                    (this.episodeData.mujoco_images ? this.episodeData.mujoco_images.length * 5 : 0) :
                    this.episodeData.trajectory.length;

                if (this.currentFrame < maxFrames - 1) {
                    this.animationTimer = setTimeout(() => this.animate(), this.animationSpeed);
                } else {
                    this.pause();
                }
            }

            nextFrame() {
                if (!this.episodeData) return;

                const maxFrames = this.currentView === 'mujoco' ?
                    (this.episodeData.mujoco_images ? this.episodeData.mujoco_images.length * 5 : 0) :
                    this.episodeData.trajectory.length;

                if (this.currentFrame < maxFrames - 1) {
                    this.currentFrame++;
                    this.updateDisplay();
                }
            }

            updateDisplay() {
                if (this.currentView === 'mujoco') {
                    this.updateMujocoDisplay();
                } else {
                    this.drawTrajectory();
                }
                this.updateStats();
            }

            draw() {
                if (!this.episodeData) return;

                const ctx = this.ctx;
                const data = this.episodeData;

                // Clear canvas
                ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

                // Draw court
                ctx.strokeStyle = '#27ae60';
                ctx.lineWidth = 3;
                ctx.strokeRect(
                    this.offsetX - (this.courtLength/2) * this.scale,
                    this.offsetY - (this.courtWidth/2) * this.scale,
                    this.courtLength * this.scale,
                    this.courtWidth * this.scale
                );

                // Fill court
                ctx.fillStyle = 'rgba(39, 174, 96, 0.2)';
                ctx.fillRect(
                    this.offsetX - (this.courtLength/2) * this.scale,
                    this.offsetY - (this.courtWidth/2) * this.scale,
                    this.courtLength * this.scale,
                    this.courtWidth * this.scale
                );

                // Draw tennis ball
                ctx.fillStyle = '#f1c40f';
                ctx.beginPath();
                ctx.arc(
                    this.offsetX + data.tennis_ball[0] * this.scale,
                    this.offsetY + data.tennis_ball[1] * this.scale,
                    8,
                    0,
                    2 * Math.PI
                );
                ctx.fill();
                ctx.strokeStyle = '#000';
                ctx.lineWidth = 2;
                ctx.stroke();

                // Draw goal tolerance circle
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.arc(
                    this.offsetX + data.tennis_ball[0] * this.scale,
                    this.offsetY + data.tennis_ball[1] * this.scale,
                    data.goal_tolerance * this.scale,
                    0,
                    2 * Math.PI
                );
                ctx.stroke();

                // Draw trajectory
                if (data.trajectory.length > 0) {
                    ctx.strokeStyle = '#3498db';
                    ctx.lineWidth = 3;
                    ctx.beginPath();

                    for (let i = 0; i <= Math.min(this.currentStep, data.trajectory.length - 1); i++) {
                        const pos = data.trajectory[i];
                        const x = this.offsetX + pos[0] * this.scale;
                        const y = this.offsetY + pos[1] * this.scale;

                        if (i === 0) {
                            ctx.moveTo(x, y);
                        } else {
                            ctx.lineTo(x, y);
                        }
                    }
                    ctx.stroke();

                    // Draw robot position
                    if (this.currentStep < data.trajectory.length) {
                        const robotPos = data.trajectory[this.currentStep];
                        const x = this.offsetX + robotPos[0] * this.scale;
                        const y = this.offsetY + robotPos[1] * this.scale;

                        // Robot body (rectangle)
                        ctx.fillStyle = '#e74c3c';
                        ctx.fillRect(x - 10, y - 6, 20, 12);

                        // Robot direction indicator
                        ctx.strokeStyle = '#000';
                        ctx.lineWidth = 2;
                        ctx.beginPath();
                        ctx.moveTo(x, y);
                        ctx.lineTo(x + 15, y);
                        ctx.stroke();

                        // Robot wheels (simplified)
                        ctx.fillStyle = '#000';
                        ctx.fillRect(x - 12, y - 8, 4, 4); // Front left
                        ctx.fillRect(x + 8, y - 8, 4, 4);  // Front right
                        ctx.fillRect(x - 12, y + 4, 4, 4); // Rear left
                        ctx.fillRect(x + 8, y + 4, 4, 4);  // Rear right
                    }

                    // Draw start and end points
                    if (data.trajectory.length > 0) {
                        // Start point
                        const startPos = data.trajectory[0];
                        ctx.fillStyle = '#27ae60';
                        ctx.beginPath();
                        ctx.arc(
                            this.offsetX + startPos[0] * this.scale,
                            this.offsetY + startPos[1] * this.scale,
                            6,
                            0,
                            2 * Math.PI
                        );
                        ctx.fill();

                        // End point
                        const endPos = data.trajectory[data.trajectory.length - 1];
                        ctx.fillStyle = data.success ? '#27ae60' : '#e74c3c';
                        ctx.beginPath();
                        ctx.arc(
                            this.offsetX + endPos[0] * this.scale,
                            this.offsetY + endPos[1] * this.scale,
                            6,
                            0,
                            2 * Math.PI
                        );
                        ctx.fill();
                    }
                }

                // Draw legend
                this.drawLegend();
            }

            drawLegend() {
                const ctx = this.ctx;
                const legendX = 20;
                let legendY = 30;

                ctx.fillStyle = 'white';
                ctx.font = '14px Arial';

                ctx.fillText('Legend:', legendX, legendY);
                legendY += 20;

                // Tennis ball
                ctx.fillStyle = '#f1c40f';
                ctx.beginPath();
                ctx.arc(legendX + 10, legendY, 5, 0, 2 * Math.PI);
                ctx.fill();
                ctx.fillStyle = 'white';
                ctx.fillText('Tennis Ball', legendX + 20, legendY + 5);

                legendY += 20;

                // Robot
                ctx.fillStyle = '#e74c3c';
                ctx.fillRect(legendX + 5, legendY - 5, 10, 6);
                ctx.fillStyle = 'white';
                ctx.fillText('Robot', legendX + 20, legendY);

                legendY += 20;

                // Trajectory
                ctx.strokeStyle = '#3498db';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(legendX + 5, legendY);
                ctx.lineTo(legendX + 15, legendY);
                ctx.stroke();
                ctx.fillStyle = 'white';
                ctx.fillText('Path', legendX + 20, legendY + 5);

                legendY += 20;

                // Goal tolerance
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.arc(legendX + 10, legendY, 8, 0, 2 * Math.PI);
                ctx.stroke();
                ctx.fillStyle = 'white';
                ctx.fillText('Goal Tolerance', legendX + 20, legendY + 5);
            }

            drawTrajectory() {
                if (!this.episodeData) return;

                const ctx = this.ctx;
                const data = this.episodeData;

                // Clear canvas
                ctx.clearRect(0, 0, this.trajectoryCanvas.width, this.trajectoryCanvas.height);

                // Draw court
                ctx.strokeStyle = '#27ae60';
                ctx.lineWidth = 2;
                ctx.strokeRect(
                    this.offsetX - (this.courtLength/2) * this.scale,
                    this.offsetY - (this.courtWidth/2) * this.scale,
                    this.courtLength * this.scale,
                    this.courtWidth * this.scale
                );

                // Fill court
                ctx.fillStyle = 'rgba(39, 174, 96, 0.2)';
                ctx.fillRect(
                    this.offsetX - (this.courtLength/2) * this.scale,
                    this.offsetY - (this.courtWidth/2) * this.scale,
                    this.courtLength * this.scale,
                    this.courtWidth * this.scale
                );

                // Draw tennis ball
                ctx.fillStyle = '#f1c40f';
                ctx.beginPath();
                ctx.arc(
                    this.offsetX + data.tennis_ball[0] * this.scale,
                    this.offsetY + data.tennis_ball[1] * this.scale,
                    6,
                    0,
                    2 * Math.PI
                );
                ctx.fill();

                // Draw trajectory up to current frame
                const currentStep = Math.min(this.currentFrame, data.trajectory.length - 1);
                if (data.trajectory.length > 0) {
                    ctx.strokeStyle = '#3498db';
                    ctx.lineWidth = 3;
                    ctx.beginPath();

                    for (let i = 0; i <= currentStep; i++) {
                        const pos = data.trajectory[i];
                        const x = this.offsetX + pos[0] * this.scale;
                        const y = this.offsetY + pos[1] * this.scale;

                        if (i === 0) {
                            ctx.moveTo(x, y);
                        } else {
                            ctx.lineTo(x, y);
                        }
                    }
                    ctx.stroke();

                    // Draw current robot position
                    if (currentStep < data.trajectory.length) {
                        const robotPos = data.trajectory[currentStep];
                        const x = this.offsetX + robotPos[0] * this.scale;
                        const y = this.offsetY + robotPos[1] * this.scale;

                        ctx.fillStyle = '#e74c3c';
                        ctx.beginPath();
                        ctx.arc(x, y, 8, 0, 2 * Math.PI);
                        ctx.fill();
                    }
                }
            }

            updateStats() {
                if (!this.episodeData) return;

                const data = this.episodeData;
                const currentStep = Math.min(this.currentFrame, data.trajectory.length - 1);
                const currentPos = data.trajectory[currentStep];
                const distance = Math.sqrt(
                    Math.pow(currentPos[0] - data.tennis_ball[0], 2) +
                    Math.pow(currentPos[1] - data.tennis_ball[1], 2)
                );

                document.getElementById('distance').textContent = distance.toFixed(2) + 'm';
                document.getElementById('steps').textContent = currentStep + 1;

                // Check physics stability (simple check based on position changes)
                let physicsStatus = '✅ Stable';
                if (currentStep > 0) {
                    const prevPos = data.trajectory[currentStep - 1];
                    const displacement = Math.sqrt(
                        Math.pow(currentPos[0] - prevPos[0], 2) +
                        Math.pow(currentPos[1] - prevPos[1], 2)
                    );
                    if (displacement > 1.0) { // Large displacement might indicate instability
                        physicsStatus = '⚠️ Large movement';
                    }
                }
                document.getElementById('physicsStatus').textContent = physicsStatus;

                // Update progress bar
                const progress = (currentStep + 1) / data.trajectory.length * 100;
                document.getElementById('progressBar').style.width = progress + '%';
            }
        }

        // Initialize visualization when page loads
        document.addEventListener('DOMContentLoaded', () => {
            new NavigationVisualizer();
        });
    </script>
</body>
</html>'''

    html_file = os.path.join(save_dir, "navigation_visualization.html")
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"Web visualization HTML created: {html_file}")
    return html_file

def find_available_port(start_port=8000, max_attempts=10):
    """Find an available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        try:
            with socketserver.TCPServer(("", port), http.server.SimpleHTTPRequestHandler):
                pass
            return port
        except OSError:
            continue
    return None

def start_web_server(directory="web_visualization", preferred_port=8000):
    """Start a local web server for visualization"""
    try:
        # Change to the visualization directory
        original_dir = os.getcwd()
        os.chdir(directory)

        # Find an available port
        port = find_available_port(preferred_port)
        if port is None:
            raise Exception(f"Could not find an available port starting from {preferred_port}")

        # Create a custom handler to serve the HTML file by default
        class CustomHandler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/' or self.path == '':
                    self.path = '/navigation_visualization.html'
                return super().do_GET()

            def log_message(self, format, *args):
                # Suppress server logs
                pass

            def end_headers(self):
                # Add CORS headers for better compatibility
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET')
                self.send_header('Cache-Control', 'no-cache')
                super().end_headers()

        with socketserver.TCPServer(("", port), CustomHandler) as httpd:
            abs_path = os.path.abspath(directory)
            html_path = os.path.join(abs_path, 'navigation_visualization.html')

            print(f"\n🚀 本地Web服务器已启动!")
            print(f"🌐 浏览器访问: http://localhost:{port}")
            print(f"📁 服务目录: {abs_path}")
            print(f"📄 主页文件: {html_path}")
            print(f"💡 按 Ctrl+C 停止服务器")

            # Provide file access instructions for headless environments
            print(f"\n📋 无头环境访问方法:")
            print(f"   文件路径: file://{html_path}")
            print(f"   或使用: python -m http.server {port} -d {directory}")

            # Try to open browser (will fail gracefully in headless environments)
            try:
                webbrowser.open(f"http://localhost:{port}")
                print(f"✅ 浏览器已自动打开")
            except Exception as browser_error:
                print(f"ℹ️ 无法自动打开浏览器 (可能在无头环境): {browser_error}")
                print(f"请手动在浏览器中访问: http://localhost:{port}")

            httpd.serve_forever()

    except KeyboardInterrupt:
        print("\n🛑 Web服务器已停止")
    except Exception as e:
        print(f"❌ 启动Web服务器失败: {e}")
        print("💡 您可以直接打开HTML文件:")
        html_path = os.path.join(os.path.abspath(directory), 'navigation_visualization.html')
        print(f"   文件路径: file://{html_path}")

        # Try alternative ports
        alt_port = find_available_port(8080)
        if alt_port:
            print(f"💡 或者使用备用端口: python -m http.server {alt_port} -d {directory}")

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Test trained Mecanum tennis ball navigation policy with visualization')
    parser.add_argument('--model', type=str, default='./saved_models/mecanum_navigator/SAC_v0/v0_0.zip',
                       help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=5, help='Number of test episodes')
    parser.add_argument('--max_steps', type=int, default=2000, help='Maximum steps per episode')
    parser.add_argument('--gui', action='store_true', help='Enable graphical user interface (shows tennis ball target)')
    parser.add_argument('--delay', type=float, default=0.05, help='Delay between steps in GUI mode (seconds)')
    parser.add_argument('--verbose_gui', action='store_true', help='Enable verbose GUI information display')
    parser.add_argument('--gl_backend', type=str, default=None, choices=['osmesa', 'egl', 'glfw'],
                       help='Force specific graphics backend (auto-detect if not specified)')
    parser.add_argument('--web_viz', action='store_true', help='Enable web-based visualization (HTML5 animation)')
    parser.add_argument('--serve_web', action='store_true', help='Start local web server after creating visualization')
    args = parser.parse_args()

    print("🎯 测试训练好的Mecanum网球导航策略...")

    # Setup graphics backend
    if args.gui:
        backend_success = setup_graphics_backend(args.gl_backend)
        if not backend_success:
            print("⚠️ 图形后端设置失败，GUI可能无法正常工作")

    print(f"🖥️  GUI模式: {'已启用 (显示网球目标)' if args.gui else '已禁用'}")
    print(f"🎨 图形后端: {os.environ.get('MUJOCO_GL', 'default')}")
    print(f"📊 测试集数: {args.episodes}")
    print(f"⏰ 最大步数: {args.max_steps}")
    print(f"⏳ GUI延迟: {args.delay}s")

    if args.gui:
        print("\n💡 GUI使用提示:")
        print("   • 使用鼠标拖拽旋转视角")
        print("   • 滚轮缩放视图")
        print("   • 每个episode开始时会同步显示新的网球位置")
        print("   • 按Enter键继续到下一集")
        print("   • 在无头环境中GUI可能不可用，将自动降级到轨迹可视化")
        print("-" * 60)

    # 注册环境
    import sys

    # 添加当前脚本目录到Python路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    # 导入环境类并注册
    from envs.mecanum_navigator.mecanum_navigator_v1 import MecanumNavigatorEnv
    register(
        id="MecanumNavigator-v1",
        entry_point=lambda **kwargs: MecanumNavigatorEnv(**kwargs),
        max_episode_steps=args.max_steps
    )

    # 创建临时环境用于模型加载
    temp_render_mode = None
    temp_env = gym.make("MecanumNavigator-v1", render_mode=temp_render_mode)

    # 加载训练好的模型
    model_path = args.model
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first using:")
        print("python scripts/train_mecanum_navigator.py --model SAC --total_timesteps 10000")
        return

    # 定义正确的空间对象用于模型加载
    action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float64)
    observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float64)

    custom_objects = {
        'action_space': action_space,
        'observation_space': observation_space,
    }

    # 尝试加载模型，自动检测算法类型
    model = None
    algorithms = [SAC, DDPG]  # 按优先级排序

    for algorithm_class in algorithms:
        try:
            model = algorithm_class.load(model_path, env=temp_env, custom_objects=custom_objects)
            print(f"Successfully loaded {algorithm_class.__name__} model from {model_path} with custom objects")
            break
        except Exception as e:
            try:
                model = algorithm_class.load(model_path, env=temp_env)
                print(f"Successfully loaded {algorithm_class.__name__} model from {model_path} (fallback)")
                break
            except Exception as e2:
                print(f"Failed to load as {algorithm_class.__name__}: {e2}")
                continue

    if model is None:
        print("Failed to load model with any supported algorithm")
        temp_env.close()
        return

    # 关闭临时环境
    temp_env.close()

    # 创建测试环境
    # For GUI mode, we need render_mode="human" to enable rendering
    render_mode = "human" if args.gui else None
    print(f"🔧 创建测试环境 (render_mode: {render_mode})...")
    env = gym.make("MecanumNavigator-v1", render_mode=render_mode)
    print("✅ 测试环境创建成功")

    # 获取MuJoCo模型和数据对象用于GUI显示
    mujoco_model = env.unwrapped.model
    mujoco_data = env.unwrapped.data

    viewer = None
    xvfb = None
    if args.gui:
        try:
            print("🚀 初始化GUI显示系统...")
            print(f"   图形后端: {os.environ.get('MUJOCO_GL', 'default')}")
            print(f"   模型文件: {env.unwrapped.xml_file}")
            print(f"   环境尺寸: {env.unwrapped.config['navigation'].get('court_length', 11.885):.1f}m × {env.unwrapped.config['navigation'].get('court_width', 8.23):.1f}m")

            # Start virtual display for headless environments
            display_var = os.environ.get('DISPLAY', '')
            is_headless = not display_var or not display_var.startswith(':')

            if is_headless:
                print("📺 启动虚拟显示 (Xvfb) 用于无头环境...")
                try:
                    # Try direct subprocess method first
                    xvfb_proc = start_xvfb(display_num=99)
                    if xvfb_proc:
                        xvfb = xvfb_proc  # For compatibility with cleanup code
                        print("✅ 虚拟显示启动成功 (subprocess方法)")
                    else:
                        # Fallback to xvfbwrapper if available
                        if XVFB_AVAILABLE:
                            print("🔄 尝试xvfbwrapper备用方法...")
                            xvfb = Xvfb(width=1280, height=720, colordepth=24, display=99)
                            xvfb.start()
                            time.sleep(2)
                            if xvfb.proc.poll() is None:
                                os.environ['DISPLAY'] = ':99'
                                print("✅ 虚拟显示启动成功 (xvfbwrapper备用方法)")
                            else:
                                raise Exception("xvfbwrapper进程异常退出")
                        else:
                            raise Exception("无可用Xvfb启动方法")
                except Exception as xvfb_error:
                    print(f"⚠️ 虚拟显示启动失败: {xvfb_error}")
                    print("❌ 无法启动GUI，请检查系统配置")
                    raise Exception("虚拟显示启动失败，无法启用GUI模式")
            elif display_var and display_var.startswith(':'):
                print(f"🎯 使用现有显示: {display_var}")
                xvfb = None
            else:
                print("⚠️ 未检测到有效显示环境")
                xvfb = None

            print("🖥️ 启动MuJoCo GUI查看器...")

            # Test if mujoco.viewer is available
            try:
                import mujoco.viewer
                print("   MuJoCo viewer模块导入成功")
            except ImportError as ie:
                raise Exception(f"MuJoCo viewer模块不可用: {ie}")

            # Try to launch the viewer
            viewer = mujoco.viewer.launch_passive(
                mujoco_model,
                mujoco_data,
                show_left_ui=False,   # Disable left UI panel to reduce rendering load
                show_right_ui=False   # Disable right UI panel for stability
            )
            print("✅ GUI查看器启动成功")

            # Test initial sync
            if viewer:
                print("🔄 执行初始同步测试...")
                viewer.sync()
                print("✅ 初始同步成功")
            print("💡 GUI模式已启用 - 您将看到实时的机器人导航可视化")
            print("   使用方向键或鼠标可以调整视角")
            print("-" * 60)

        except Exception as e:
            print(f"❌ GUI启动失败: {e}")
            print("🔍 调试信息:")
            print(f"   DISPLAY环境变量: {os.environ.get('DISPLAY', '未设置')}")
            print(f"   图形后端: {os.environ.get('MUJOCO_GL', '未设置')}")
            print(f"   XVFB可用: {XVFB_AVAILABLE}")
            print(f"   虚拟显示状态: {'已启动' if xvfb else '未启动'}")

            # Try to provide helpful troubleshooting tips
            if not XVFB_AVAILABLE:
                print("💡 提示: 安装xvfbwrapper以支持无头环境GUI: pip install xvfbwrapper")
            if 'MUJOCO_GL' not in os.environ:
                print("💡 提示: 设置图形后端，例如: export MUJOCO_GL=egl")

            print("🔄 降级到无头模式，使用轨迹可视化")
            args.gui = False
            # Stop virtual display if it was started
            if xvfb:
                xvfb.stop()
                xvfb = None
    
    # 运行多个测试episode
    success_count = 0

    for episode in range(args.episodes):
        print(f"\n--- Episode {episode + 1}/{args.episodes} ---")

        obs, info = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        episode_start_time = time.time()

        # 收集数据用于可视化
        robot_positions = []
        tennis_ball_positions = []  # 新增：网球位置历史
        tennis_ball_position = env.unwrapped.goal.copy()

        # Web可视化数据
        web_viz_data = {
            "tennis_ball": tennis_ball_position.copy(),
            "trajectory": [],
            "mujoco_images": []
        }

        # 显示网球位置
        print(f"网球位置: ({tennis_ball_position[0]:.2f}, {tennis_ball_position[1]:.2f})")

        # GUI模式下的初始同步 - 每个episode都需要重新同步以显示新的网球位置
        if viewer:
            try:
                # 显示初始状态信息
                court_length = env.unwrapped.config["navigation"].get("court_length", 11.885)
                court_width = env.unwrapped.config["navigation"].get("court_width", 8.23)
                print(f"🎾 Episode {episode + 1}: 网球场尺寸 {court_length:.1f}m × {court_width:.1f}m")
                print(f"🎯 目标网球位置: ({tennis_ball_position[0]:.2f}, {tennis_ball_position[1]:.2f})")

                # 强制同步viewer以确保显示最新的网球位置
                viewer.sync()

                # 显示小车初始位置
                robot_pos = env.unwrapped.data.qpos[7:9]
                initial_distance = np.linalg.norm(robot_pos - tennis_ball_position)
                print(f"🤖 小车初始位置: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f}), 距离网球: {initial_distance:.2f}m")

                # 额外等待并再次同步确保渲染完成
                time.sleep(0.1)
                viewer.sync()

                print(f"✅ GUI同步完成 - Episode {episode + 1} 开始测试")
                print("-" * 50)

            except Exception as e:
                print(f"⚠️ GUI同步警告: {e}")
                print("继续测试但GUI可能显示不完整")
        else:
            # 无GUI模式：记录初始位置
            robot_pos = env.unwrapped.data.qpos[7:9]  # 小车位置在qpos[7:9]
            robot_positions.append(robot_pos.copy())

        while not done and step_count < args.max_steps:
            # 使用训练好的策略选择动作
            action, _ = model.predict(obs, deterministic=True)

            # 调试输出：显示动作和观测
            if step_count % 20 == 0:  # 每20步输出一次
                tennis_ball_distance = obs[0] * env.unwrapped.config['navigation']['diagonal_length']
                tennis_ball_position = env.unwrapped.goal
                robot_pos = env.unwrapped.data.qpos[7:9]  # 小车位置在qpos[7:9]
                print(".1f")
                print(f"  网球位置: ({tennis_ball_position[0]:.2f}, {tennis_ball_position[1]:.2f})")
                print(f"  当前位置: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")
                print(f"  Action: {action}")
                print(f"  Obs[0]: {obs[0]:.4f}, Obs[1]: {obs[1]:.4f}, Obs[2]: {obs[2]:.4f}")

            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)

            # 收集位置数据用于可视化
            robot_pos = env.unwrapped.data.qpos[7:9]  # 小车位置在qpos[7:9]
            current_tennis_pos = env.unwrapped.goal.copy()  # 获取当前网球位置

            if not args.gui:  # 传统轨迹图
                robot_positions.append(robot_pos.copy())
                tennis_ball_positions.append(current_tennis_pos)  # 记录网球位置历史

            # Web可视化数据收集
            if args.web_viz:
                web_viz_data["trajectory"].append(robot_pos.copy())

                # 尝试截取MuJoCo图像 (仅在有显示环境时有效)
                if step_count % 30 == 0 or step_count < 5:
                    try:
                        mujoco_model = env.unwrapped.model
                        mujoco_data = env.unwrapped.data
                        # Use smaller resolution to avoid framebuffer issues
                        screenshot = capture_mujoco_screenshot(mujoco_model, mujoco_data, width=320, height=240)
                        if screenshot:
                            web_viz_data["mujoco_images"].append({
                                "step": step_count,
                                "timestamp": step_count * env.unwrapped.dt,
                                "image": screenshot
                            })
                            print(f"📸 Captured MuJoCo image at step {step_count}")
                        else:
                            # Only warn once to avoid spam
                            if step_count == 0:
                                print(f"ℹ️ MuJoCo图像捕获不可用 (可能是无头环境)")
                    except Exception as e:
                        # Only warn once to avoid spam
                        if step_count == 0:
                            print(f"ℹ️ MuJoCo图像捕获失败: {str(e)[:50]}... (将在有显示环境时自动启用)")

            # 检查碰撞检测（小车碰到网球）
            collision_detected = False
            try:
                # 检查是否有接触点
                for i in range(env.unwrapped.data.ncon):
                    contact = env.unwrapped.data.contact[i]
                    # 获取两个几何体的名称
                    geom1_name = mujoco.mj_id2name(env.unwrapped.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
                    geom2_name = mujoco.mj_id2name(env.unwrapped.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)

                    # 检查是否是小车与网球的碰撞
                    if ((geom1_name and 'summit' in geom1_name and geom2_name == 'goal_ball') or
                        (geom2_name and 'summit' in geom2_name and geom1_name == 'goal_ball')):
                        collision_detected = True
                        print(f"[COLLISION] 小车与网球发生碰撞！导航任务成功完成。")
                        terminated = True
                        break
            except Exception as e:
                # 如果碰撞检测失败，继续运行
                pass

            done = terminated or truncated

            total_reward += reward
            step_count += 1

            # GUI模式：同步显示并提供实时反馈
            if viewer:
                try:
                    viewer.sync()

                    # 每10步显示一次实时状态（GUI模式）
                    if step_count % 10 == 0:
                        current_distance = obs[0] * env.unwrapped.config['navigation']['diagonal_length']
                        robot_pos = env.unwrapped.data.qpos[7:9]
                        print(f"📍 步数 {step_count}: 距离 {current_distance:.2f}m, 位置 ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")

                    time.sleep(args.delay)  # 控制显示速度

                except Exception as e:
                    print(f"⚠️ GUI显示错误: {e}")
                    # 如果GUI出错，关闭GUI并继续测试
                    viewer.close()
                    viewer = None
                    args.gui = False
                    print("GUI已关闭，继续无GUI模式测试")

            # 打印状态信息
            if step_count % 50 == 0:
                tennis_ball_distance = obs[0] * env.unwrapped.config['navigation']['diagonal_length']  # 反归一化
                tennis_ball_position = env.unwrapped.goal
                robot_pos = env.unwrapped.data.qpos[7:9]  # 小车位置在qpos[7:9]
                elapsed_time = time.time() - episode_start_time
                print(".1f")
                print(f"    当前位置: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")

        episode_time = time.time() - episode_start_time
        print(".2f")

        # 检查导航结果
        final_distance = obs[0] * env.unwrapped.config['navigation']['diagonal_length']
        goal_tolerance = env.unwrapped.config['navigation']['goal_tolerance']
        success = final_distance < goal_tolerance

        # GUI模式：最终状态同步
        if viewer:
            try:
                # 最后一次同步以显示最终状态
                time.sleep(0.2)  # 短暂等待让用户看到最终状态
                viewer.sync()

                # 显示最终统计信息
                final_robot_pos = env.unwrapped.data.qpos[7:9]
                print(f"🏁 最终位置: ({final_robot_pos[0]:.2f}, {final_robot_pos[1]:.2f})")
                print(f"📊 总步数: {step_count}, 总时间: {episode_time:.2f}s")
                print(f"💰 总奖励: {total_reward:.2f}")

            except Exception as e:
                print(f"⚠️ GUI最终同步警告: {e}")

        # 显示结果
        if success:
            success_count += 1
            print(f"🎉 [SUCCESS] Episode {episode + 1}: 小车成功导航到网球位置!")
            print(f"   📏 最终距离: {final_distance:.3f}m (容差: {goal_tolerance:.3f}m)")
            print(f"   ⏱️  用时: {episode_time:.2f}s, 步数: {step_count}")
        else:
            print(f"❌ [FAILED] Episode {episode + 1}: 小车未能到达网球位置")
            print(f"   📏 最终距离: {final_distance:.3f}m (容差: {goal_tolerance:.3f}m)")
            print(f"   ⏱️  用时: {episode_time:.2f}s, 步数: {step_count}")

            # 显示失败原因分析
            if env.unwrapped.failed:
                print("   💥 失败原因: 小车超出网球场边界")
            elif step_count >= args.max_steps:
                print("   ⏰ 失败原因: 达到最大步数限制")

        # 生成导航轨迹可视化（如果GUI失败或无GUI模式）
        if not args.gui or (args.gui and not viewer):
            # 创建输出文件夹
            output_dir = "navigation_plots"
            os.makedirs(output_dir, exist_ok=True)
            plot_filename = os.path.join(output_dir, f"navigation_episode_{episode + 1}.png")
            create_navigation_plot(robot_positions, tennis_ball_position, tennis_ball_positions, success, episode + 1, env, plot_filename)

        # 生成Web可视化数据
        if args.web_viz:
            web_viz_dir = "web_visualization"
            json_file = save_navigation_data(web_viz_data["trajectory"], tennis_ball_position, episode + 1, success, env, web_viz_dir)

            # 在最后一个episode创建HTML文件
            if episode == args.episodes - 1:
                html_file = create_web_visualization(web_viz_dir)
                abs_html_path = os.path.abspath(html_file)

                print(f"\n🎉 Web可视化文件已创建!")
                print(f"📁 数据目录: {web_viz_dir}/")
                print(f"📄 HTML文件: {abs_html_path}")

                # Provide multiple access methods
                print(f"\n🌐 访问方法:")
                print(f"   1️⃣ 直接打开文件: file://{abs_html_path}")
                print(f"   2️⃣ 本地服务器: cd {web_viz_dir} && python -m http.server 8000")
                print(f"   3️⃣ 自动服务器: 使用 --serve_web 参数")

                # Create a simple launcher script
                launcher_script = os.path.join(web_viz_dir, "launch_server.py")
                with open(launcher_script, 'w') as f:
                    f.write(f'''#!/usr/bin/env python3
import http.server
import socketserver
import webbrowser
import os

# Change to the directory containing this script
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress server logs

    def do_GET(self):
        if self.path == '/':
            self.path = '/navigation_visualization.html'
        return super().do_GET()

port = 8000
print(f"🚀 启动Mecanum导航可视化服务器...")
print(f"📁 服务目录: {{script_dir}}")
print(f"🌐 访问地址: http://localhost:{{port}}")

try:
    with socketserver.TCPServer(("", port), QuietHandler) as httpd:
        print("✅ 服务器已启动，按 Ctrl+C 停止")
        print(f"💡 在浏览器中打开: http://localhost:{{port}}")

        # Try to open browser
        try:
            webbrowser.open(f"http://localhost:{{port}}")
        except:
            pass

        httpd.serve_forever()
except KeyboardInterrupt:
    print("\\n🛑 服务器已停止")
except Exception as e:
    print(f"❌ 服务器启动失败: {{e}}")
    print("💡 尝试使用不同的端口或检查端口占用")
''')

                launcher_abs_path = os.path.abspath(launcher_script)
                print(f"🚀 启动脚本: python {launcher_abs_path}")

        # 如果是GUI模式且viewer还在运行，等待用户确认或继续
        if viewer and viewer.is_running():
            print("Press Enter to continue to next episode...")
            try:
                input()
            except EOFError:
                # 非交互式环境，自动等待2秒
                time.sleep(2.0)
                print("Continuing automatically...")

    # 打印总体统计
    success_rate = success_count / args.episodes * 100
    print("\n=== Test Summary ===")
    print(f"Total episodes: {args.episodes}")
    print(f"Successful episodes: {success_count}")
    print(".1f")

    # 启动Web服务器（如果启用）
    if args.web_viz and args.serve_web:
        print("\n🌐 启动Web可视化服务器...")
        try:
            start_web_server("web_visualization", 8000)
        except Exception as e:
            print(f"⚠️ Web服务器启动失败: {e}")
            print("💡 尝试备用方法...")
            # Provide manual access instructions
            viz_dir = "web_visualization"
            html_file = os.path.join(os.path.abspath(viz_dir), 'navigation_visualization.html')
            print(f"📄 直接打开文件: file://{html_file}")
            print(f"🖥️ 或启动服务器: cd {viz_dir} && python -m http.server 8080")

    # 关闭viewer
    if viewer:
        viewer.close()

    # 停止虚拟显示
    if xvfb:
        print("Stopping virtual display...")
        xvfb.stop()
        print("Virtual display stopped")

    env.close()

if __name__ == "__main__":
    xvfb = None
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保虚拟显示被停止
        if 'xvfb' in locals() and xvfb:
            print("Stopping virtual display...")
            xvfb.stop()
            print("Virtual display stopped")
        print("Test completed.")