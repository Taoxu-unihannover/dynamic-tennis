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

        # 扩展观察空间：增加横向速度
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float64)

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

        # 随机生成网球位置 (在球场内随机出现)
        # 确保网球不会和小车初始位置重叠
        min_distance_from_robot = 1.0  # 网球距离小车初始位置的最小距离

        # 定义网球可以出现的区域（避免小车初始位置附近）
        # x范围：球场宽度内，但避开小车初始位置
        tennis_x_min = -half_court_width/2 + 0.3  # 距离左边界30cm
        tennis_x_max = half_court_width/2 - 0.3    # 距离右边界30cm

        # y范围：从小车前方的安全距离开始，到球场前方边界
        tennis_y_min = robot_start_y + min_distance_from_robot  # 距离小车至少1米
        tennis_y_max = half_court_length/2 - 0.3               # 距离前边界30cm

        # 随机生成网球位置
        tennis_x = np.random.uniform(tennis_x_min, tennis_x_max)
        tennis_y = np.random.uniform(tennis_y_min, tennis_y_max)

        # Set tennis ball position (网球导航目标位置)
        self.goal = np.array([tennis_x, tennis_y])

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

        # 构建10维观察空间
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
        """网球导航奖励函数"""
        # Robot position is now at qpos[7:9] due to goal_body free joint
        robot_pos = self.data.qpos[7:9].copy()
        curr_distance = self.distance(robot_pos, self.goal)
        
        # 简化的奖励函数设计
        # 主要奖励：距离减少 (大幅增强)
        distance_reward = (self.prev_distance - curr_distance) * self.config["reward_scales"].get("distance_incentive")
        

        # 小控制惩罚
        control_cost = -0.001 * np.sum(np.abs(self.data.ctrl[:4]))

        # 轻微步数惩罚 (每步固定惩罚，而非累积)
        step_penalty = self.config["reward_scales"].get("step_penalty", -0.5)

        # 终止奖励
        payoff = 0
        if self.failed:
            payoff = min(self.config["reward_scales"].get("terminal_payoff"))  # 出界惩罚
        elif self.reached:
            payoff = max(self.config["reward_scales"].get("terminal_payoff"))    # 到达奖励 (大幅增强)

        total_reward = distance_reward + control_cost + step_penalty + payoff
        
        self.prev_distance = curr_distance
        
        return total_reward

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

        # 定义边界检查条件列表
        # 网球场边界通常设置为 [-8, 8] x [-8, 8] 的正方形区域
        # 超出任一边界都算失败
        conditions = [
            (x < -8 or x > 8),  # x坐标超出左右边界
            (y < -8 or y > 8),   # y坐标超出上下边界
            step_count > self.config["mujoco"].get("max_steps")
        ]

        # 使用any()函数检查是否有任一条件为真
        # 如果机器人位置超出边界，标记为失败
        if any(conditions):
            # 设置失败标志：机器人开出网球场边界
            self.failed = True
            # 一旦失败，episode将终止并给予负奖励