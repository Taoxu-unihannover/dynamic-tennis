import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import os
import sys
import yaml

# 动态导入基类
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
navigaterobot_path = os.path.join(project_root, "scripts", "envs", "navigaterobot")

if navigaterobot_path not in sys.path:
    sys.path.insert(0, navigaterobot_path)

from navigaterobot_v2 import WTRBlockReacherEnv

def load_config(cfg_file):
    """Load configuration from YAML file"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
    cfg_file_path = os.path.join(project_root, "scripts", "cfg", cfg_file)
    with open(cfg_file_path, 'r', encoding='utf-8') as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    return config

class MecanumNavigatorEnv(WTRBlockReacherEnv):
    def __init__(self, **kwargs):
        # 修改模型路径为Mecanum小车
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
        xml_file = os.path.join(project_root, "mujoco_mecanum/robots/summit_xl_description/summit_xls.xml")

        # 加载Mecanum配置文件
        config = load_config("mecanum_navigator.yaml")

        # 设置默认参数
        default_kwargs = {
            'xml_file': xml_file,
            'config': config,
            'frame_skip': config["mujoco"].get("frame_skip", 5),
            'reset_noise_scale': config["mujoco"].get("reset_noise_scale", 0.1),
            'error': config["mujoco"].get("error", 0.01),
            'radius': config["mujoco"].get("radius", 0.2),
            'maxv': config["dynamics"].get("max_linear_velocity", 2.0),
            'maxw': config["dynamics"].get("max_angular_velocity", 1.5),
        }

        # 合并参数
        default_kwargs.update(kwargs)

        # 初始化父类
        super().__init__(**default_kwargs)

        # Store xml_file path for GUI debugging
        self.xml_file = xml_file

        # Store initial position for reset (important for proper initialization)
        self.init_pos = self.data.qpos.copy()

        # Ensure diagonal_length is set from config (for distance normalization)
        self.diagonal_length = self.config["navigation"].get("diagonal_length", 14.45)

        # 重新定义动作空间：麦克纳姆轮自然控制 [forward/backward, strafe left/right, rotation]
        # 范围 [-1, 1] x 3
        self.action_space = spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float64)

        # 扩展观察空间：增加横向速度和网球速度信息
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float64)

        # Mecanum轮参数
        self.wheel_base = config["mecanum"].get("wheel_base", 0.445)
        self.track_width = config["mecanum"].get("track_width", 0.409)
        self.wheel_radius = config["mecanum"].get("wheel_radius", 0.120)

        # 初始化sweep角度（基类reset方法需要）
        # 在任何时候都要确保sweep存在
        self.sweep = 0.0

        # 初始化步数计数器，用于步数惩罚
        self.step_count = 0
        self.max_v,self.max_w = config["dynamics"].get("max_linear_velocity"), config["dynamics"].get("max_angular_velocity")
        self.a_lin_max, self.a_ang_max = config["dynamics"].get("max_linear_acceleration"), config["dynamics"].get("max_angular_acceleration")

    def reset(self, seed=None, options=None):
        """重写reset方法以适配Mecanum模型"""
        # 注意：训练时传递的seed用于环境其他部分的确定性，但网球位置保持随机
        # 只有在显式测试可重复性时才设置种子
        if options and options.get('deterministic', False):
            # 仅在明确要求确定性时才设置种子
            if seed is not None:
                np.random.seed(seed)
        else:
            # 正常情况下使用时间+进程ID确保网球位置随机
            import time
            import os
            current_seed = int(time.time() * 1000000) + os.getpid()
            np.random.seed(current_seed % (2**32 - 1))

        # Reset episode termination flags
        self.reached, self.failed = False, False

        # Reset step count for episode-based penalties
        self.step_count = 0

        # 标准网球场尺寸 (单打半场)
        # 网球场总长度: 23.77m, 单打半场长度: 23.77/2 = 11.885m
        # 网球场单打宽度: 8.23m
        half_court_length = self.config["navigation"].get("court_length", 11.885)  # 单打半场长度 (标准尺寸)
        half_court_width = self.config["navigation"].get("court_width", 8.23)     # 单打半场宽度 (标准尺寸)

        # 计算边界位置
        court_back = -half_court_length/2

        # 小车起始位置：确保小车完全在边界内，有足够的安全边距
        robot_start_x = 0.0  # 中心线

        # 计算安全起始位置：距离边界留出小车长度的一半 + 额外边距
        safe_margin = 0.6  # 小车长度的一半 + 20cm安全边距
        robot_start_y = court_back + safe_margin  # 确保小车后部不会超出边界

        # 网球出现在小车对面的单打半场边界线上
        # 对面边界线位置：球场前方边界
        opposite_boundary_y = half_court_length/2 - 0.3  # 距离前方边界30cm

        # 网球在边界线上随机出现，x方向在球场宽度内
        tennis_x_min = -half_court_width/2 + 0.3  # 距离左边界30cm
        tennis_x_max = half_court_width/2 - 0.3    # 距离右边界30cm

        # 随机生成网球在边界线上的位置
        tennis_x = np.random.uniform(tennis_x_min, tennis_x_max)
        tennis_y = opposite_boundary_y

        # 设置网球初始位置
        self.goal = np.array([tennis_x, tennis_y])

        # 设置网球移动速度：向小车所在方向移动（负y方向为主）
        # 随机x方向速度：左右小幅移动
        tennis_vx = np.random.uniform(-1.0, 1.0)  # x方向随机速度 m/s
        # y方向速度：主要向小车方向移动，添加随机性
        tennis_vy = np.random.uniform(-2.0, -0.5)  # y方向负速度，向小车移动 m/s

        # 存储网球速度用于后续更新
        self.tennis_velocity = np.array([tennis_vx, tennis_vy])

        # Reset Mujoco simulation state to initial configuration (EXCEPT goal position)
        # Copy init_pos but keep goal position unchanged
        self.data.qpos[:] = self.init_pos.copy()  # Reset positions (includes goal_body at origin)
        self.data.qvel[:] = np.zeros(self.model.nv)  # Reset velocities to zero
        self.data.time = 0.0  # Reset simulation time

        # Update goal visualization position (sets qpos[0:7] for the tennis ball) AFTER reset
        self._update_goal_visualization()

        # Set robot to baseline center position (网球场底线中间)
        robot_start_pos = np.array([robot_start_x, robot_start_y, 0.0, 1.0, 0.0, 0.0, 0.0])  # x, y, z, qw, qx, qy, qz
        self.data.qpos[7:14] = robot_start_pos

        # Apply the new state to the simulation
        self.set_state(self.data.qpos, self.data.qvel)

        # Forward kinematics to update all derived quantities (important for GUI rendering)
        mujoco.mj_forward(self.model, self.data)

        # Calculate initial distance from robot to goal
        # Robot position is now at qpos[7:9] due to goal_body free joint
        robot_pos = self.data.qpos[7:9].copy()
        self.prev_distance = self.distance(robot_pos, self.goal)

        # Estimate minimum time required to reach goal
        observation = self._get_obs()
        info = self._get_reset_info()

        # Ensure sweep is initialized
        self.sweep = abs(self.sweep) if hasattr(self, 'sweep') else 0.0

        self.t_accepted = (self.distance(robot_pos, self.goal) / self.max_v) + \
                         (self.sweep / self.max_w) + \
                         self.config["reward_scales"].get("grace_time_period", 5)

        return observation, info

    def _update_goal_visualization(self):
        """Update the position of the tennis ball visualization in the MuJoCo scene"""
        try:
            # For free joints, we only need to update the qpos (dynamic state), not the model body_pos (static definition)
            goal_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "goal_joint")
            if goal_joint_id >= 0:
                # Reset both position and velocity for the free joint
                joint_qpos_adr = self.model.jnt_qposadr[goal_joint_id]
                joint_qvel_adr = self.model.jnt_dofadr[goal_joint_id]

                # Set position (x, y, z, qw, qx, qy, qz)
                self.data.qpos[joint_qpos_adr:joint_qpos_adr+7] = [
                    self.goal[0], self.goal[1], 0.067,  # position
                    1.0, 0.0, 0.0, 0.0  # orientation (identity quaternion)
                ]

                # Set velocity to zero (prevent drifting)
                self.data.qvel[joint_qvel_adr:joint_qvel_adr+6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        except Exception as e:
            # If goal visualization fails, just continue (not critical for functionality)
            print(f"Goal visualization update failed: {e}")
            pass

    def _get_obs(self):
        """扩展观察空间以支持全向运动"""
        # 对于Mecanum模型，机器人是第二个自由关节，在qpos[7:14]
        robot_pos = self.data.qpos[7:9].copy()  # x, y 位置 (只关心2D导航)
        robot_quat = self.data.qpos[10:14].copy()  # 四元数 [x, y, z, w]

        # 计算欧拉角 - 从四元数提取机器人的偏航角
        robot_euler = self._quat_to_euler(robot_quat)
        yaw = robot_euler[2]  # 偏航角(yaw)

        # 机器人速度 (vx, vy, vz, wx, wy, wz) - 机器人的自由关节速度在qvel[6:12]
        robot_vel = self.data.qvel[6:12].copy()

        # 目标位置关系
        rel_x, rel_y = self.goal[0] - robot_pos[0], self.goal[1] - robot_pos[1]

        # 计算目标角度和相对角度
        goal_angle = np.arctan2(rel_y, rel_x)
        rel_angle = self._normalize_angle(goal_angle - yaw)

        # 存储sweep角度用于时间估计（基类需要）
        self.sweep = abs(rel_angle)

        # 距离归一化
        goal_distance = np.sqrt(rel_x**2 + rel_y**2)
        goal_distance_norm = goal_distance / self.diagonal_length

        # 角度归一化
        yaw_norm = yaw / (2 * np.pi)
        goal_angle_norm = goal_angle / (2 * np.pi)
        rel_angle_norm = rel_angle / np.pi

        # 速度归一化 (使用配置文件中的限制)
        max_vel = self.config["dynamics"].get("max_linear_velocity", 3.0)  # 最大线速度 m/s
        max_ang_vel = self.config["dynamics"].get("max_angular_velocity", 1.5)  # 最大角速度 rad/s
        vel_norm = robot_vel.copy()
        vel_norm[:3] /= max_vel  # 线速度归一化
        vel_norm[3:] /= max_ang_vel  # 角速度归一化

        # 网球速度归一化
        tennis_vel_norm = self.tennis_velocity.copy()
        tennis_vel_norm /= max_vel  # 使用相同的最大线速度进行归一化

        # 构建12维观察空间
        observation = np.array([
            goal_distance_norm,  # 目标距离 (0)
            goal_angle_norm,     # 目标角度 (1)
            rel_angle_norm,      # 相对角度 (2)
            yaw_norm,           # 机器人朝向 (3)
            vel_norm[0],        # vx (前向速度) (4)
            vel_norm[1],        # vy (横向速度) (5)
            vel_norm[2],        # vz (垂直速度) (6)
            vel_norm[3],        # wx (滚转角速度) (7)
            vel_norm[4],        # wy (俯仰角速度) (8)
            vel_norm[5],        # wz (偏航角速度) (9)
            tennis_vel_norm[0], # 网球x方向速度 (10)
            tennis_vel_norm[1], # 网球y方向速度 (11)
        ])

        return observation

    @property
    def truncated(self):
        return self.failed
    @property
    def terminated(self):
        return self.reached

    def step(self, action):
        """Mecanum轮控制步进"""
        # Increment step count for episode-based penalties
        self.step_count += 1

        x_move = action[0]    # x轴移动 (前进/后退)
        y_move = action[1]    # y轴移动 (左右平移)
        rotate = action[2]    # 旋转

        # 标准化麦克纳姆轮控制
        front_left = x_move - y_move - rotate   # 左前轮
        front_right = x_move + y_move + rotate  # 右前轮
        back_left = x_move + y_move - rotate    # 左后轮
        back_right = x_move - y_move + rotate   # 右后轮

        # 归一化以避免超出范围
        wheel_commands = np.array([front_left, front_right, back_left, back_right])
        max_val = np.max(np.abs(wheel_commands))
        if max_val > 1.0:
            wheel_commands /= max_val

        # 将[-1, 1]范围的轮子命令转换为实际扭矩
        actual_torques = self.denormalize(*wheel_commands)
        ctrl = self.data.ctrl.copy()

        # 根据模型执行器顺序映射控制信号
        # 模型执行器顺序: front_right, front_left, back_right, back_left
        ctrl[0] = actual_torques[1]  # front_right_wheel (actuator 0)
        ctrl[1] = actual_torques[0]  # front_left_wheel (actuator 1)
        ctrl[2] = actual_torques[3]  # back_right_wheel (actuator 2)
        ctrl[3] = actual_torques[2]  # back_left_wheel (actuator 3)

        self.do_simulation(ctrl, self.frame_skip)

        # ===== 阶段3: 更新网球位置 =====
        # 网球以恒定初始速度直线运动，无边界反弹
        dt = self.frame_skip * self.model.opt.timestep  # 计算时间步长

        # 记录移动前的位置，用于调试
        old_position = self.goal.copy()

        # 按照恒定速度直线移动（网球可以飞出球场边界）
        self.goal += self.tennis_velocity * dt

        # 不进行边界检查，网球可以自由飞出球场
        tennis_x, tennis_y = self.goal
        # 注意：网球现在可以飞出球场边界，不会被反弹回来

        # 调试输出：检查网球是否按预期移动
        if hasattr(self, '_debug_counter'):
            self._debug_counter += 1
        else:
            self._debug_counter = 0

        # 每100步检查一次轨迹是否正确
        if self._debug_counter % 100 == 0:
            movement = self.goal - old_position
            expected_movement = self.tennis_velocity * dt
            if not np.allclose(movement, expected_movement, atol=1e-6):
                print(f"⚠️ 网球运动异常! 实际移动: {movement}, 期望移动: {expected_movement}")
                print(f"   网球速度: {self.tennis_velocity}, 时间步长: {dt}")

        # 注意：可视化更新现在由测试代码控制，避免GUI闪烁

        # ===== 阶段4: 加速度限制检查 =====
        # 计算实际的线加速度和角加速度（使用仿真提供的加速度数据）
        # qacc 直接来自 Mujoco 的加速度计算，更准确
        a_linear = np.linalg.norm(self.data.qacc[6:9])     # 线加速度大小
        a_angular = np.linalg.norm(self.data.qacc[9:12])   # 角加速度大小
  
        # ===== 阶段8: 检查终止条件 =====
        # 更新 reached/failed 标志，检查是否达到目标或出界
        self.checkFlags(self.step_count)


        # ===== 阶段6: 及时完成奖励 =====
        # 奖励在规定时间内完成导航任务
        # inTimeCost = 时间系数 × (接受时间 - 实际用时)
        # 完成得越快，奖励越高
        if self.reached:
            inTimeCost = float(self.config["reward_scales"].get("inTimeCost")) * (self.t_accepted - self.data.time)
        else:
            inTimeCost = 0

        # 基础奖励
        reward = self.reward + inTimeCost

        # # 添加生存奖励：每步不超出边界就有小额奖励
        # if not self.failed:
        #     survival_bonus = self.config["reward_scales"].get("survival_bonus", 1.0)
        #     reward += survival_bonus

        observation = self._get_obs()
        terminated, truncated = self.terminated, self.truncated
        info = self._get_info()
        
        # Store info for plotting/analysis (required by callback)
        self.datatoplot = info

        # 打印episode结束信息（训练时使用）
        if terminated or truncated:
            # 在episode结束时重新获取机器人位置
            robot_pos = self.data.qpos[7:9].copy()
            final_distance = self.distance(robot_pos, self.goal)
            if self.reached:
                print(f"[SUCCESS] 小车成功导航到网球位置! 距离: {final_distance:.2f}m, 步数: {self.step_count}")
            elif self.failed:
                print(f"[FAILED] 小车超出网球场边界或达到最大步数限制! 距离: {final_distance:.2f}m, 步数: {self.step_count}")
            else:
                print(f"[UNKNOWN] Episode结束, 距离: {final_distance:.2f}m, 步数: {self.step_count}")
        
        return observation, reward, terminated, truncated, info

    def _quat_to_euler(self, quat):
        """
        四元数转欧拉角 (ZYX顺序)

        四元数来源:
        - Mujoco物理引擎计算得到，表示刚体的当前旋转状态
        - 通过积分关节速度得到，保持数值稳定性

        参数:
            quat: 四元数 [x, y, z, w] 来自 self.data.qpos[3:7]

        返回:
            [roll, pitch, yaw]: 欧拉角，单位为弧度

        计算公式:
        - roll (滚转): 绕x轴旋转
        - pitch (俯仰): 绕y轴旋转
        - yaw (偏航): 绕z轴旋转
        """
        x, y, z, w = quat

        # 计算roll (x轴旋转)
        t0 = 2.0 * (w * x + y * z)
        t1 = 1.0 - 2.0 * (x * x + y * y)
        roll = np.arctan2(t0, t1)

        # 计算pitch (y轴旋转)
        t2 = 2.0 * (w * y - z * x)
        t2 = np.clip(t2, -1.0, 1.0)  # 防止数值误差导致超出arcsin定义域
        pitch = np.arcsin(t2)

        # 计算yaw (z轴旋转)
        t3 = 2.0 * (w * z + x * y)
        t4 = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(t3, t4)

        return np.array([roll, pitch, yaw])

    def _normalize_angle(self, angle):
        """角度归一化到 [-pi, pi]"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def denormalize(self, *torques):
        """将[-1, 1]范围的轮子命令转换为实际扭矩值[-50, 50]"""
        wheel_torque_limits = self.config["dynamics"].get("wheel_torque_limit", 50.0)
        denormalized_torques = []
        for torque in torques:
            # 将 [-1, 1] 范围映射到 [-torque_limits, torque_limits]
            actual_torque = torque * wheel_torque_limits
            denormalized_torques.append(actual_torque)
        return np.array(denormalized_torques)

    def _get_info(self):
        """获取环境信息用于日志记录"""
        info = {}

        # 基本导航信息
        # 网球的自由关节在qpos[0:7]，机器人的自由关节在qpos[7:14]
        robot_pos = self.data.qpos[7:9].copy()  # 机器人位置 (x, y)
        goal_distance = self.distance(robot_pos, self.goal)

        # 机器人速度：自由关节的速度在qvel[6:12] (vx, vy, vz, wx, wy, wz)
        robot_vel = self.data.qvel[6:12].copy()

        # 轮子速度：应该在机器人自由关节之后，假设在qvel[12:16]
        # 让我检查一下模型的实际结构
        try:
            # 尝试获取轮子关节的速度
            wheel_start_idx = 12  # 假设轮子在qvel[12:16]
            wheel_velocities = self.data.qvel[wheel_start_idx:wheel_start_idx+4]
        except:
            # 如果索引错误，使用默认值
            wheel_velocities = [0.0, 0.0, 0.0, 0.0]

        # 填充信息字典
        info['total_reward'] = 0.0  # 将在step中更新
        info['linear_velocity_x'] = float(robot_vel[0])  # x方向线速度
        info['linear_velocity_y'] = float(robot_vel[1])  # y方向线速度
        info['angular_velocity'] = float(robot_vel[5])   # 偏航角速度 (wz)
        info['goal_distance'] = float(goal_distance)     # 到目标距离
        info['positional_error'] = float(goal_distance)  # 位置误差

        # 轮子速度信息
        for i in range(4):
            info[f'wheel_{i+1}_velocity'] = float(wheel_velocities[i])

        return info

    @property
    def reward(self):
        """
        网球导航奖励函数 - 专门针对移动网球场景优化

        核心思想：从简单的距离追逐升级为智能预测拦截
        传统RL: 仅仅奖励距离减少
        移动网球: 奖励速度对齐 + 相对速度 + 预测性行为

        奖励组成：
        1. 距离奖励: 基础的接近目标奖励
        2. 速度对齐奖励: 鼓励向网球方向移动 (预测性)
        3. 相对速度奖励: 网球靠近时奖励追击速度 (拦截性)
        4. 控制惩罚: 防止过度控制输入
        5. 步数惩罚: 鼓励高效完成任务
        6. 终止奖励: 成功/失败的最终反馈
        """
        # ===== 基础距离奖励 =====
        # 获取机器人当前位置 (qpos[7:9] 是机器人主体的x,y坐标)
        robot_pos = self.data.qpos[7:9].copy()
        curr_distance = self.distance(robot_pos, self.goal)

        # 距离减少奖励: (上一步距离 - 当前距离) * 权重
        # 原理: 每当机器人离网球更近时给予正奖励
        # 权重: 5000 (配置文件中设置)，大幅增强接近行为
        distance_reward = (self.prev_distance - curr_distance) * self.config["reward_scales"].get("distance_incentive")

        # ===== 移动网球特有奖励机制 =====
        # 传统奖励只考虑距离，移动网球需要考虑速度和预测

        # 1. 机器人当前速度 (线速度分量 vx, vy)
        robot_vel = self.data.qvel[6:8].copy()  # 机器人线速度 (vx, vy)

        # 2. 相对速度 = 机器人速度 - 网球速度
        # 物理意义: 机器人相对于网球的运动速度
        relative_velocity = robot_vel - self.tennis_velocity

        # ===== 速度对齐奖励 (预测性奖励) =====
        # 通俗解释：像打篮球时，不是傻傻跟着球跑，而是提前判断球会飞到哪里并冲过去
        #
        # 升级版本：真正的轨迹预测！
        # 不是"向当前网球位置移动"，而是"预测网球未来位置，提前移动到拦截点"

        # 步骤1: 获取预测性目标 (可能是网球未来的拦截点)
        predictive_target = self._get_predictive_target()

        # 步骤2: 计算预测目标的方向 (而不是当前网球位置)
        target_direction = predictive_target - robot_pos  # 指向预测拦截点的向量
        target_distance = np.linalg.norm(target_direction)

        # 步骤3: 归一化方向向量 (变成长度为1的方向指示器)
        if target_distance > 0:
            target_direction_norm = target_direction / target_distance  # 指向拦截点的单位向量
        else:
            target_direction_norm = np.array([0.0, 0.0])  # 避免除零

        # 步骤4: 计算速度对齐度 (机器人速度 · 预测目标方向)
        # 几何意义: 机器人速度在"指向预测拦截点方向"上的投影长度
        # 正值越大: 机器人朝着预测的拦截点跑 (大力奖励!)
        # 负值越大: 机器人背离预测的拦截点跑 (严重惩罚!)
        velocity_alignment = np.dot(robot_vel, target_direction_norm)

        # 步骤5: 对齐奖励 = 对齐度 × 权重
        # 权重50.0: 让这个奖励足够重要，引导机器人学会"预测性导航"
        velocity_alignment_reward = velocity_alignment * self.config["reward_scales"].get("velocity_alignment", 50.0)

        # 举例说明：
        # 网球向右前方飞，预测拦截点在右侧，机器人向右跑: 对齐度 = +2.0 → 奖励 = +100
        # 网球向右前方飞，预测拦截点在右侧，机器人向左跑: 对齐度 = -1.5 → 奖励 = -75
        # 网球就在眼前，预测目标就是当前网球: 对齐度 = +1.0 → 奖励 = +50

        # ===== 相对速度奖励 (拦截性奖励) =====
        # 通俗解释：像足球守门员看到球飞过来，不是慢慢走过去，而是冲刺去拦截
        #
        # 升级版本：结合轨迹预测！
        # 在预测拦截点附近时，奖励机器人更快移动

        relative_speed_reward = 0

        # 条件1: 网球正在向机器人方向移动 (y方向速度为负)
        # 为什么只在网球靠近时奖励? 因为如果网球在远离，机器人追得再快也没用
        if self.tennis_velocity[1] < 0:  # 网球vy < 0 (向机器人飞来)
            # 条件2: 距离预测拦截点小于3米 (关键拦截范围)
            # 现在用预测目标距离，而不是当前网球距离
            predictive_target = self._get_predictive_target()
            predictive_distance = np.linalg.norm(predictive_target - robot_pos)

            if predictive_distance < 3.0:
                # 计算相对速度大小 = |机器人速度 - 网球速度|
                # 物理意义: 机器人相对于网球的运动速度
                relative_speed = np.linalg.norm(relative_velocity)

                # 相对速度奖励: 相对速度 × 权重
                # 原理: 接近预测拦截点时，奖励机器人更快移动
                # 权重20.0: 在关键时刻大幅奖励主动拦截
                relative_speed_reward = relative_speed * 20.0

                # 举例说明：
                # 网球向右前方飞，预测拦截点在右侧，机器人快速向右跑: 相对速度 = 2.5 → 奖励 = +50
                # 网球就在眼前，机器人慢慢接近: 相对速度 = 0.5 → 奖励 = +10
                # 网球远离，机器人静止不动: 相对速度 = 0 → 奖励 = 0

        # ===== 控制效率惩罚 =====
        # 控制惩罚: 防止机器人使用过大的控制输入
        # 权重降低: 从 -0.001 到 -0.0005 (降低50%)
        # 原因: 移动网球需要更积极的控制，不应过度惩罚
        control_cost = -0.0005 * np.sum(np.abs(self.data.ctrl[:4]))

        # ===== 时间效率惩罚 =====
        # 步数惩罚: 鼓励机器人尽快完成任务
        # 权重减少: 从 -0.5 到 -0.3 (降低40%)
        # 原因: 移动网球任务更复杂，需要更多时间探索
        step_penalty = self.config["reward_scales"].get("step_penalty", -0.3)

        # ===== 任务完成奖励 =====
        # 终止状态奖励: 成功/失败的最终反馈
        payoff = 0
        if self.failed:
            # 出界失败: 大幅负奖励 (-10000)
            # 失败原因：机器人超出边界 或 网球超出 [-8, 8] x [-8, 8] 边界
            payoff = min(self.config["reward_scales"].get("terminal_payoff"))
        elif self.reached:
            # 成功接球: 大幅正奖励 (+10000)
            payoff = max(self.config["reward_scales"].get("terminal_payoff"))

        # ===== 总奖励计算 =====
        # 组合所有奖励分量
        total_reward = (distance_reward +           # 基础接近奖励
                       velocity_alignment_reward +  # 预测性导航奖励
                       relative_speed_reward +      # 拦截性奖励
                       control_cost +               # 控制效率惩罚
                       step_penalty +               # 时间效率惩罚
                       payoff)                      # 任务完成奖励

        # 更新距离历史，用于下一歩的距离奖励计算
        self.prev_distance = curr_distance

        return total_reward

    def _calculate_interception_point(self):
        """
        计算网球直线轨迹的最优拦截点 - 精确几何解法

        通俗解释：网球沿直线飞行，机器人计算能同时到达轨迹上同一点的最佳位置

        数学原理：
        网球轨迹: P(t) = P_ball + t * V_ball, t ≥ 0
        求解点P在轨迹上，使得：
        ||P - P_robot|| / V_robot_max = ||P - P_ball|| / ||V_ball||

        几何解法：
        1. 建立以机器人为圆心、半径随时间变化的圆
        2. 找到与网球轨迹直线的交点
        3. 选择最优的交点作为拦截位置
        """
        robot_pos = self.data.qpos[7:9]  # 机器人当前位置 P_robot
        ball_pos = self.goal              # 网球当前位置 P_ball
        ball_vel = self.tennis_velocity   # 网球速度向量 V_ball

        # 机器人最大速度
        max_robot_speed = self.config["dynamics"].get("max_linear_velocity", 5.0)

        # 网球速度大小
        ball_speed = np.linalg.norm(ball_vel)

        # 边界情况处理
        if ball_speed < 1e-6:  # 网球几乎不动
            return ball_pos

        # 轨迹方向单位向量
        trajectory_dir = ball_vel / ball_speed

        # 步骤1: 向量设置
        # 从网球到机器人的向量
        ball_to_robot = robot_pos - ball_pos

        # 步骤2: 投影计算
        # 计算机器人位置在轨迹线上的投影
        projection_scalar = np.dot(ball_to_robot, trajectory_dir)
        projection_point = ball_pos + projection_scalar * trajectory_dir

        # 步骤3: 距离计算
        dist_to_trajectory = np.linalg.norm(robot_pos - projection_point)

        # 步骤4: 解二次方程
        # 我们要求解: ||P - P_robot|| / V_robot = ||P - P_ball|| / V_ball
        # 令P = P_ball + s * trajectory_dir，则s为轨迹参数
        #
        # 距离方程:
        # ||(P_ball + s*dir) - P_robot|| / V_robot = |s| / V_ball
        #
        # 展开后是二次方程，我们取正根

        # 二次方程系数: a*s^2 + b*s + c = 0
        # 其中: dist^2 = (s*dir_x + dx)^2 + (s*dir_y + dy)^2
        dx = ball_pos[0] - robot_pos[0]
        dy = ball_pos[1] - robot_pos[1]
        dir_x, dir_y = trajectory_dir

        speed_ratio = max_robot_speed / ball_speed

        # 二次方程: A*s^2 + B*s + C = 0
        A = dir_x**2 + dir_y**2 - speed_ratio**2
        B = 2 * (dir_x*dx + dir_y*dy)
        C = dx**2 + dy**2

        # 判别式
        discriminant = B**2 - 4*A*C

        if discriminant < 0 or abs(A) < 1e-6:
            # 无解或退化情况，返回距离机器人最近的轨迹点
            return projection_point

        # 解方程 (取正根，对应网球前进方向)
        sqrt_disc = np.sqrt(discriminant)
        s1 = (-B + sqrt_disc) / (2*A)
        s2 = (-B - sqrt_disc) / (2*A)

        # 选择合理的解 (s > 0，表示网球前进方向)
        s = s1 if s1 > 0 else s2
        if s <= 0:
            # 如果两个解都是负的，返回当前网球位置
            return ball_pos

        # 计算拦截点
        interception_point = ball_pos + s * trajectory_dir

        # 步骤5: 合理性检查
        # 计算到达时间
        time_to_intercept = np.linalg.norm(interception_point - robot_pos) / max_robot_speed

        # 如果需要时间太长或拦截点太远，退回到跟随模式
        if time_to_intercept > 8.0:  # 超过8秒太久了
            return ball_pos

        return interception_point

    def _get_predictive_target(self):
        """
        获取预测性目标位置 - 在奖励函数中使用

        如果距离较远，使用预测拦截点
        如果距离很近，使用当前网球位置 (精确导航)
        """
        robot_pos = self.data.qpos[7:9]
        current_distance = np.linalg.norm(self.goal - robot_pos)

        # 如果网球很近 (3米内)，直接追逐当前网球
        if current_distance < 3.0:
            return self.goal

        # 如果网球较远，预测拦截点
        return self._calculate_interception_point()

    def checkFlags(self,step_count):
        """
        检查环境终止条件：目标到达和边界超出

        该方法在每个step结束时调用，更新reached和failed标志，
        这些标志决定episode是否结束以及奖励计算
        """

        # ===== 检查目标到达条件 =====
        # 获取机器人当前位置（x, y坐标）
        # qpos[7:9] 对应机器人主体的x、y位置坐标
        robot_pos = self.data.qpos[7:9].copy()

        # 计算机器人当前位置到目标位置的欧几里得距离
        # distance方法通常计算两点间的直线距离
        curr_goal_distance = self.distance(robot_pos, self.goal)

        # 检查是否到达目标：距离小于等于允许的半径范围
        # self.radius 是目标到达的容差，通常设为很小的值（如0.2米）
        if curr_goal_distance <= self.config["navigation"].get("goal_tolerance", 0.2):
            # 设置成功标志：机器人成功到达目标位置
            self.reached = True
            # 一旦到达目标，episode将终止并给予正奖励

        # ===== 检查边界超出条件 =====
        # 解包机器人位置坐标
        x, y = robot_pos

        # 机器人边界检查：超出 [-8, 8] x [-8, 8] 区域算失败
        robot_out_of_bounds = (x < -8 or x > 8 or y < -8 or y > 8)

        # 网球边界检查：网球超出 [-8, 8] x [-8, 8] 区域算失败
        tennis_x, tennis_y = self.goal
        tennis_out_of_bounds = (tennis_x < -8 or tennis_x > 8 or tennis_y < -8 or tennis_y > 8)

        # 时间限制
        time_limit_exceeded = step_count > self.config["mujoco"].get("max_steps")

        # 合并所有终止条件
        conditions = [robot_out_of_bounds, tennis_out_of_bounds, time_limit_exceeded]

        # 使用any()函数检查是否有任一条件为真
        # 如果机器人位置超出边界，标记为失败
        if any(conditions):
            # 设置失败标志：机器人开出网球场边界
            self.failed = True
            # 一旦失败，episode将终止并给予负奖励