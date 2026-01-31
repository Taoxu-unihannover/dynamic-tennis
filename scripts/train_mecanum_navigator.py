# 导入必要的库和模块
import gymnasium as gym  # Gymnasium 强化学习环境库
from stable_baselines3 import PPO, A2C, DDPG, TD3, SAC  # Stable Baselines3 强化学习算法
import os  # 操作系统接口，用于文件路径操作
from gymnasium.envs.registration import register  # 注册自定义环境
from stable_baselines3.common.callbacks import BaseCallback  # 回调基类，用于训练过程中的监控
from stable_baselines3.common.vec_env import SubprocVecEnv  # 并行环境包装器
import argparse  # 命令行参数解析
import torch  # PyTorch 深度学习框架
from stable_baselines3.common.utils import set_random_seed  # 随机种子设置工具
from stable_baselines3.common.env_checker import check_env  # 环境检查工具
import sys  # 系统路径管理
import time  # 时间模块，用于GUI显示控制


# 全局常量定义
NCPUS = int(os.environ.get('NCPUS', 2))  # 并行训练使用的CPU核心数，可通过环境变量设置

# 创建环境的工厂函数，支持并行环境实例化
def create_env(env_id, rank, render_mode, seed=0):
    """
    创建网球导航训练环境的工厂函数

    训练目标：让Mecanum轮小车学会自动导航到平面上指定的网球位置

    参数:
        env_id: 环境ID字符串
        rank: 并行环境实例的序号 (0, 1, 2...)
        render_mode: 渲染模式 ("human", "rgb_array", None)
        seed: 随机种子

    返回:
        _init: 返回环境创建函数的函数 (工厂模式)
    """
    def _init():
        # 在子进程中注册环境
        from envs.mecanum_navigator.mecanum_navigator_v1 import MecanumNavigatorEnv
        register(
            id="MecanumNavigator-v1",
            entry_point=lambda **kwargs: MecanumNavigatorEnv(**kwargs),
            max_episode_steps=2000
        )

        # 创建环境实例
        env = gym.make(env_id, render_mode=render_mode)
        # 设置随机种子，确保可重复性
        env.reset(seed=seed + rank)
        # 返回未包装的环境 (用于并行训练)
        return env.unwrapped

    # 设置全局随机种子
    set_random_seed(seed)
    return _init

# 专门为 Mecanum 轮导航环境设计的回调类
class MecanumPlotsCallback(BaseCallback):
    """
    Stable Baselines3 回调类，专门用于 Mecanum 轮导航环境的指标记录

    相比通用回调，记录了更多全向运动相关的指标
    """

    def __init__(self, verbose=1):
        """
        初始化回调对象

        参数:
            verbose: 日志详细程度 (0=静默, 1=基本信息)
        """
        super(MecanumPlotsCallback, self).__init__(verbose)

    def _on_rollout_end(self) -> None:
        """
        在每次 rollout 结束时记录 Mecanum 轮导航相关的指标

        包括全向运动的 x/y 线速度分量，以及导航相关的距离指标
        """
        try:
            info = self.model.env.unwrapped.get_attr("datatoplot")[0]
            # 记录全向运动的速度分量 (Mecanum 轮特有)
            self.logger.record("rollout/linear_velocity_x", info["linear_velocity_x"])  # x方向线速度
            self.logger.record("rollout/linear_velocity_y", info["linear_velocity_y"])  # y方向线速度
            self.logger.record("rollout/angular_velocity", info["angular_velocity"])    # 角速度
            # 记录导航相关指标
            self.logger.record("rollout/goal_distance", info["goal_distance"])          # 到目标距离
            self.logger.record("rollout/positional_error", info["positional_error"])    # 位置误差
        except:
            pass  # 如果获取失败则跳过 (环境兼容性)

    def _on_step(self) -> bool:
        """
        每训练步调用，返回 True 继续训练

        返回:
            bool: 始终返回 True，保持训练继续
        """
        return True

def main():
    """
    主训练函数，专门用于训练 Mecanum 轮导航机器人自动导航到移动网球位置

    训练目标：让小车能够自动导航并接住移动的网球，实现网球接球机器人功能

    支持从头开始训练或从现有模型继续训练，针对移动网球场景优化

    使用示例:
        # 从头开始训练移动网球导航 (推荐参数)
        python train_mecanum_navigator.py --model SAC --total_timesteps 15000

        # 从现有模型继续训练
        python train_mecanum_navigator.py --resume --load_model ./saved_models/mecanum_navigator/SAC_v0/v0_0_0.zip --model SAC --total_timesteps 15000

        # 启用GUI显示训练进度 (每10次迭代显示一次)
        python train_mecanum_navigator.py --model SAC --total_timesteps 15000 --gui --gui_frequency 10

    移动网球优化特性:
    - 观察空间扩展到12维 (增加网球速度信息)
    - 奖励函数包含速度对齐和相对速度奖励
    - 更大的网络容量 (1024,512) 处理复杂预测任务
    - 更长的训练时间适应移动目标预测难度
    - 支持实时GUI可视化训练进度，显示移动网球轨迹
    """
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="Mecanum 轮网球导航机器人强化学习训练脚本 - 训练小车自动导航并接住移动网球 (针对移动网球场景优化)")

    # 定义命令行参数 (相比通用版本更简化，默认值更适合 Mecanum 轮)
    parser.add_argument('--env', type=str, default='mecanum_navigator',
                       help="要训练的环境类型 (固定为 Mecanum 导航)")

    parser.add_argument('--max_episode_steps', type=int, default=2000,
                       help='每个 episode 的最大步数')

    parser.add_argument('--model', type=str, default='SAC',  # 默认使用 SAC，更适合连续控制
                       choices=["DDPG", "SAC", "TD3", "PPO"],
                       help="使用的强化学习算法")

    parser.add_argument('--save_dir', type=str, default="./saved_models/",
                       help="模型保存目录")

    parser.add_argument('--save_frequency', type=int, default=50,
                       help="模型保存频率 (每多少次训练后保存一次)")

    parser.add_argument('--total_timesteps', type=int, default=15000,  # 移动网球需要更多训练时间
                       help="每次训练迭代的时间步数 (移动网球建议: 15000)")

    parser.add_argument('--render_mode', type=str, default=None,  # 默认不渲染，提高训练效率
                       choices=["human", "rgb_array", "depth_array", None],
                       help='训练时的渲染模式')

    parser.add_argument('--version', type=str, default="0",
                       help="模型版本号，用于区分不同训练运行")

    parser.add_argument('--resume', action='store_true',
                       help="是否从之前的训练结果继续训练")

    parser.add_argument('--load_model', type=str, default=None,
                       help="要加载的现有模型路径，用于继续训练")

    parser.add_argument('--gui', action='store_true',
                       help="启用图形化界面显示训练进度")

    parser.add_argument('--gui_frequency', type=int, default=10,
                       help="GUI显示频率 (每多少次训练迭代后显示一次)")

    # GPU加速训练相关参数 (针对移动网球优化)
    parser.add_argument('--learning_rate', type=float, default=5e-4,  # 移动网球稍微提高学习率
                       help="学习率 (默认: 5e-4，移动网球优化)")
    parser.add_argument('--batch_size', type=int, default=512,  # 移动网球增加批大小以提高稳定性
                       help="批大小，用于训练 (默认: 512，移动网球优化)")
    parser.add_argument('--buffer_size', type=int, default=3000000,  # 移动网球需要更大的缓冲区
                       help="经验回放缓冲区大小 (默认: 3000000，移动网球优化)")
    parser.add_argument('--net_arch', type=str, default="1024,512",  # 移动网球增加网络容量处理额外观察维度
                       help="网络架构，逗号分隔的隐藏层大小 (默认: 1024,512，移动网球优化)")
    parser.add_argument('--gradient_clipping', type=float, default=None,
                       help="梯度裁剪阈值 (默认: None)")
    parser.add_argument('--target_update_interval', type=int, default=1,
                       help="目标网络更新间隔 (默认: 1)")
    parser.add_argument('--gamma', type=float, default=0.99,
                       help="折扣因子 (默认: 0.99)")
    parser.add_argument('--tau', type=float, default=0.005,
                       help="软更新系数 (默认: 0.005)")

    # 解析命令行参数
    args = parser.parse_args()

    # 注册 Mecanum 轮导航环境 (专用环境，不同于通用导航环境)
    # 由于路径问题，我们直接在这里注册环境
    print("Registering Mecanum navigation environment...")

    # 添加当前脚本目录到Python路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
        print(f"Added {script_dir} to Python path")

    # 导入环境类
    try:
        from envs.mecanum_navigator.mecanum_navigator_v1 import MecanumNavigatorEnv
        print("Successfully imported MecanumNavigatorEnv")

        # 使用lambda函数注册环境
        register(
            id="MecanumNavigator-v1",
            entry_point=lambda **kwargs: MecanumNavigatorEnv(**kwargs),
            max_episode_steps=args.max_episode_steps
        )
        print("Environment registered successfully")

    except Exception as e:
        print(f"Failed to register environment: {e}")
        import traceback
        traceback.print_exc()
        return

    # 设置 TensorBoard 日志目录
    logdir = os.path.join("./runs", "mecanum_navigator")

    # 创建并检查环境
    env = gym.make("MecanumNavigator-v1", render_mode=args.render_mode)

    # 环境兼容性检查 (确保环境符合 Gymnasium 标准)
    check_env(env)

    # 根据选择的算法初始化模型
    model = None
    if args.resume and args.load_model:
        # 从现有模型继续训练
        print(f"Loading existing model from {args.load_model}")
        try:
            if args.model == "PPO":
                model = PPO.load(args.load_model, env=env, tensorboard_log=logdir)
            elif args.model == "DDPG":
                model = DDPG.load(args.load_model, env=env, tensorboard_log=logdir)
            elif args.model == "TD3":
                model = TD3.load(args.load_model, env=env, tensorboard_log=logdir)
            elif args.model == "SAC":
                model = SAC.load(args.load_model, env=env, tensorboard_log=logdir)
            print("Successfully loaded model for resume training")
        except Exception as e:
            print(f"Failed to load model: {e}")
            print("Starting training from scratch instead")
            args.resume = False

    # 如果没有成功加载模型，从头开始训练
    if model is None:
        if args.model == "PPO":
            # Proximal Policy Optimization - 适用于大多数连续控制任务
            # 解析网络架构参数 (移动网球优化)
            net_arch_list = [int(x) for x in args.net_arch.split(',')]

            ppo_kwargs = {
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "gamma": args.gamma,
                "policy_kwargs": dict(
                    net_arch=net_arch_list
                )
            }

            model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=logdir, **ppo_kwargs)
        elif args.model == "DDPG":
            # Deep Deterministic Policy Gradient - 确定性策略梯度方法
            # 解析网络架构参数 (移动网球优化)
            net_arch_list = [int(x) for x in args.net_arch.split(',')]

            ddpg_kwargs = {
                "learning_rate": args.learning_rate,
                "buffer_size": args.buffer_size,
                "batch_size": args.batch_size,
                "tau": args.tau,
                "gamma": args.gamma,
                "policy_kwargs": dict(
                    net_arch=net_arch_list
                )
            }

            model = DDPG("MlpPolicy", env, verbose=1, tensorboard_log=logdir, **ddpg_kwargs)
        elif args.model == "TD3":
            # Twin Delayed Deep Deterministic Policy Gradient - DDPG的改进版本
            # 解析网络架构参数 (移动网球优化)
            net_arch_list = [int(x) for x in args.net_arch.split(',')]

            td3_kwargs = {
                "learning_rate": args.learning_rate,
                "buffer_size": args.buffer_size,
                "batch_size": args.batch_size,
                "tau": args.tau,
                "gamma": args.gamma,
                "policy_kwargs": dict(
                    net_arch=net_arch_list
                )
            }

            model = TD3("MlpPolicy", env, verbose=1, tensorboard_log=logdir, **td3_kwargs)
        elif args.model == "SAC":
            # Soft Actor-Critic - 最大熵强化学习，适合探索复杂动作空间
            # 解析网络架构参数 (移动网球优化)
            net_arch_list = [int(x) for x in args.net_arch.split(',')]

            # SAC模型配置 (移动网球优化)
            sac_kwargs = {
                "learning_rate": args.learning_rate,
                "buffer_size": args.buffer_size,
                "batch_size": args.batch_size,
                "tau": args.tau,
                "gamma": args.gamma,
                "ent_coef": 'auto',
                "target_update_interval": args.target_update_interval,
                "policy_kwargs": dict(
                    net_arch=net_arch_list
                )
            }

            # 注意: Stable Baselines3 SAC暂不支持梯度裁剪参数
            # 如需梯度裁剪，请在自定义policy中实现

            model = SAC(
                "MlpPolicy",
                env,
                verbose=1,
                tensorboard_log=logdir,
                **sac_kwargs
            )

    # 创建模型保存目录
    filename = f"{args.model}_v{args.version}"  # 模型文件名，包含算法和版本
    path = os.path.join(args.save_dir, "mecanum_navigator", filename)
    os.makedirs(path, exist_ok=True)  # 创建目录 (如果不存在)

    # 关闭临时环境 (用于环境检查的)
    env.close()

    # 为训练创建新的并行环境
    env = SubprocVecEnv([create_env("MecanumNavigator-v1", i, args.render_mode, seed=0) for i in range(NCPUS)])

    # GUI显示环境和viewer
    gui_env = None
    viewer = None
    if args.gui:
        # Set graphics backend BEFORE importing mujoco
        os.environ['MUJOCO_GL'] = 'glfw'
        import mujoco
        import mujoco.viewer

        try:
            print("Setting up GUI visualization for training...")
            # 创建单独的GUI测试环境
            gui_env = gym.make("MecanumNavigator-v1", render_mode="human")
            mujoco_model = gui_env.unwrapped.model
            mujoco_data = gui_env.unwrapped.data

            viewer = mujoco.viewer.launch_passive(
                mujoco_model,
                mujoco_data,
                show_left_ui=False,   # Disable left UI panel to reduce rendering load
                show_right_ui=False   # Disable right UI panel for stability
            )
            print("GUI visualization enabled for training")
        except Exception as e:
            print(f"Failed to setup GUI: {e}")
            print("Continuing without GUI visualization")
            args.gui = False

    # 开始训练过程
    callback = MecanumPlotsCallback()  # 创建专用的 Mecanum 回调对象

    # 分阶段训练和保存循环
    start_iteration = 0
    if args.resume:
        # 如果是继续训练，尝试找到现有的检查点并确定起始迭代次数
        import glob
        checkpoint_pattern = os.path.join(path, f"v{args.version}_*.zip")
        existing_checkpoints = glob.glob(checkpoint_pattern)
        if existing_checkpoints:
            # 找到最新的检查点
            latest_checkpoint = max(existing_checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
            checkpoint_num = int(latest_checkpoint.split('_')[-1].split('.')[0])
            start_iteration = checkpoint_num + 1
            print(f"Resuming from checkpoint {checkpoint_num}, starting from iteration {start_iteration}")
        else:
            print("No existing checkpoints found, starting from iteration 0")

    for i in range(start_iteration, start_iteration + args.save_frequency):
        print(f"Training iteration {i+1}/{start_iteration + args.save_frequency}")  # 显示训练进度

        # 执行一轮训练
        model.learn(
            total_timesteps=args.total_timesteps,     # 本轮训练的时间步数
            reset_num_timesteps=False,                # 不重置时间步计数器 (连续训练)
            tb_log_name=filename,                     # TensorBoard 日志名称
            callback=callback                         # 训练回调，记录全向运动指标
        )

        # GUI显示训练进度
        if args.gui and gui_env and viewer and (i + 1) % args.gui_frequency == 0:
            print(f"Running GUI visualization episode (iteration {i+1})...")
            try:
                # 在GUI环境中运行一个episode来显示训练进度
                obs, info = gui_env.reset()
                done = False
                step_count = 0

                # 显示网球位置
                tennis_ball_position = gui_env.unwrapped.goal
                print(f"当前训练进度显示 - 网球位置: ({tennis_ball_position[0]:.2f}, {tennis_ball_position[1]:.2f})")

                # 初始同步 - 确保GUI显示最新的网球位置
                viewer.sync()
                print(f"GUI已同步网球位置: ({tennis_ball_position[0]:.2f}, {tennis_ball_position[1]:.2f})")
                # 额外等待确保渲染完成
                time.sleep(0.02)
                viewer.sync()

                while not done and step_count < 500:  # 限制GUI显示的步数
                    # 使用当前训练的模型预测动作
                    action, _ = model.predict(obs, deterministic=True)

                    # 在GUI中放大动作以便观察移动（训练时使用原始动作）
                    gui_action = action * 1.0  # 使用原始动作大小，避免过度放大

                    # 调试：打印前几个动作和位置
                    if step_count < 10:
                        robot_pos_before = gui_env.unwrapped.data.qpos[7:9].copy()
                        print(f"  步数 {step_count}: 动作 {action}, 位置 ({robot_pos_before[0]:.2f}, {robot_pos_before[1]:.2f})")

                    # 执行动作（使用放大的动作以便观察）
                    obs, reward, terminated, truncated, info = gui_env.step(gui_action)
                    done = terminated or truncated
                    step_count += 1

                    # 更新GUI显示
                    viewer.sync()

                    # 加快显示速度以便看到移动
                    time.sleep(0.01)

                    # 每10步显示一次状态
                    if step_count % 10 == 0:
                        tennis_ball_distance = obs[0] * gui_env.unwrapped.diagnoal_length  # 使用环境的归一化因子
                        robot_pos = gui_env.unwrapped.data.qpos[7:9]
                        print(f"  步数 {step_count}: 距离网球 {tennis_ball_distance:.2f}m, 位置 ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")

                    # 控制显示速度
                    time.sleep(0.05)

                # 检查导航结果
                final_distance = obs[0] * gui_env.unwrapped.diagnoal_length
                if gui_env.unwrapped.reached:
                    print("🎉 SUCCESS: GUI显示 - 智能体成功导航到网球位置!")
                    print(f"   最终距离: {final_distance:.3f}m (目标公差: {gui_env.unwrapped.config['navigation'].get('goal_tolerance', 0.2)}m)")
                elif gui_env.unwrapped.failed:
                    print(f"❌ FAILED: GUI显示 - 智能体超出边界，距离网球 {final_distance:.2f}m")
                else:
                    status = "进行中" if step_count < 490 else "超时"
                    print(f"⏳ {status}: 智能体距离网球还有 {final_distance:.2f}m (步数: {step_count})")

            except Exception as e:
                print(f"GUI visualization failed: {e}")

        # 保存当前模型检查点
        model.save(os.path.join(path, f"v{args.version}_{i}"))

    # 训练完成后关闭环境
    env.close()

    # 关闭GUI环境
    if gui_env:
        gui_env.close()
    if viewer:
        viewer.close()

    print("Training completed!")  # 训练完成提示

if __name__ == "__main__":
    main()