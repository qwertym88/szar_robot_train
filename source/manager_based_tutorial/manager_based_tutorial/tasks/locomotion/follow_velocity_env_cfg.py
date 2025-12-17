import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from manager_based_tutorial.tasks.locomotion.robots import SZAR_HUMANOID_CFG as ROBOT_CFG  # !!!!!!
from manager_based_tutorial.tasks.locomotion import mdp

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    # 每个地形块的尺寸（米）
    size=(8.0, 8.0),
    # 边界宽度：训练环境周围的缓冲区域（米）
    border_width=20.0,
    # 地形网格：9行 × 21列，共189个地形块，用于课程学习
    num_rows=9,
    num_cols=21,
    # 水平噪声尺度：控制地形在水平方向的细节/粗糙度（米）
    horizontal_scale=0.1,
    # 垂直噪声尺度：控制地形在垂直方向的高度变化（米）
    vertical_scale=0.01,
    # 坡度阈值：0.75（约37度），超过此坡度的区域会被裁剪或平滑
    slope_threshold=0.75,
    # 难度范围：0.0（最简单）到 1.0（最困难），配合课程学习使用
    difficulty_range=(0.0, 1.0),
    # 不使用缓存：每次生成新地形，增加随机性
    use_cache=False,
    # 子地形类型：50% 为平面地形，其余为随机生成的不规则地形
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
    },
)

CONCRETE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    # 每个地形块的尺寸（米）
    size=(8.0, 8.0),
    # 边界宽度：较小的边界用于简单测试场景
    border_width=2.0,
    # 使用单层网格（不需要多行多列复杂块，仅用于测试）
    num_rows=1,
    num_cols=1,
    # 水平尺度：较大的值保证地形细节平滑
    horizontal_scale=1.0,
    # 垂直尺度为 0：保证完全平整的地面
    vertical_scale=0.0,
    # 坡度阈值：1.0 表示不裁剪任何坡度（但这里没有起伏）
    slope_threshold=1.0,
    # 固定为最低难度：不进行课程学习
    difficulty_range=(0.0, 0.0),
    # 使用缓存：提高测试时的加载速度
    use_cache=True,
    # 100% 使用平面子地形：完全平坦的地面
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # 地面地形配置
    terrain = TerrainImporterCfg(
        # 地形在场景中的路径
        prim_path="/World/ground",
        # 地形类型："plane"（平面）或 "generator"（生成器）
        terrain_type="generator",
        # 地形生成器配置：使用鹅卵石道路配置
        terrain_generator=COBBLESTONE_ROAD_CFG,
        # 最大初始地形等级：允许从所有地形等级开始（用于课程学习）
        max_init_terrain_level=COBBLESTONE_ROAD_CFG.num_rows - 1,
        # 碰撞组：-1 表示与所有物体碰撞
        collision_group=-1,
        # 物理材质：定义摩擦和弹性
        physics_material=sim_utils.RigidBodyMaterialCfg(
            # 摩擦系数组合模式："multiply"（相乘）
            friction_combine_mode="multiply",
            # 弹性系数组合模式："multiply"（相乘）
            restitution_combine_mode="multiply",
            # 静摩擦系数
            static_friction=1.0,
            # 动摩擦系数
            dynamic_friction=1.0,
        ),
        # 是否显示调试可视化
        debug_vis=False,
    )
    # 机器人配置：使用人形机器人配置，并设置场景路径
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 接触力传感器：监测机器人所有部件的接触力，历史长度为3，跟踪空中时间
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # IMU传感器（已注释）：可用于姿态估计
    # imu = ImuCfg(prim_path="{ENV_REGEX_NS}/robot/pelvis_link/imu_link", gravity_bias=(0, 0, 0))
    # 天空光配置：提供场景照明
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0),  # 光照强度
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # 启动时事件：在环境启动时执行一次
    # 随机化物理材质：为机器人所有部件设置摩擦和弹性系数
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            # 应用于机器人的所有部件
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            # 静摩擦系数范围（当前固定为0.8）
            "static_friction_range": (0.8, 0.8),
            # 动摩擦系数范围（当前固定为0.6）
            "dynamic_friction_range": (0.6, 0.6),
            # 弹性系数范围（当前固定为0.0，完全非弹性）
            "restitution_range": (0.0, 0.0),
            # 随机化桶数：用于课程学习
            "num_buckets": 64,
        },
    )

    # 随机化基座质量：在pelvis_link上添加随机质量，增加训练鲁棒性
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            # 仅应用于pelvis_link（基座）
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis_link"),
            # 质量分布参数：在基础质量上添加-5到+5kg的随机质量
            "mass_distribution_params": (-5.0, 5.0),
            # 操作类型："add"（添加）表示在原有质量基础上增加
            "operation": "add",
        },
    )

    # 重置时事件：每次环境重置时执行
    # 外部力/力矩：在重置时对基座施加外部力/力矩（当前已禁用）
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            # 应用于pelvis_link
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis_link"),
            # 力范围：当前为0（未启用）
            "force_range": (0.0, 0.0),
            # 力矩范围：当前为0（未启用）
            "torque_range": (-0.0, 0.0),
        },
    )

    # 重置基座状态：随机化机器人的初始位置和姿态
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # 位置和姿态范围
            "pose_range": {
                "x": (-0.5, 0.5),  # x方向位置范围（米）
                "y": (-0.5, 0.5),  # y方向位置范围（米）
                "yaw": (-3.14, 3.14),  # 偏航角范围（弧度，±180度）
            },
            # 速度范围：初始速度全部为0
            "velocity_range": {
                "x": (0.0, 0.0),  # x方向线速度
                "y": (0.0, 0.0),  # y方向线速度
                "z": (0.0, 0.0),  # z方向线速度
                "roll": (0.0, 0.0),  # 滚转角速度
                "pitch": (0.0, 0.0),  # 俯仰角速度
                "yaw": (0.0, 0.0),  # 偏航角速度
            },
        },
    )

    # 重置关节状态：随机化关节的初始位置
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # 关节位置范围：相对于默认位置的0.8到1.2倍
            "position_range": (0.8, 1.2),
            # 关节速度范围：初始速度全部为0
            "velocity_range": (0.0, 0.0),
        },
    )

    # 间隔事件：在训练过程中定期执行
    # 推动机器人：定期对机器人施加随机推力，提高鲁棒性
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        # 推动间隔：每10到15秒执行一次
        interval_range_s=(10.0, 15.0),
        params={
            # 速度范围：在x和y方向施加-0.5到0.5 m/s的随机速度
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    # 基座速度命令配置：生成机器人需要跟踪的速度命令
    base_velocity = mdp.UniformVelocityCommandCfg(
        # 目标资产名称
        asset_name="robot",
        # 命令重采样时间范围：每10秒重新生成一次命令
        resampling_time_range=(10.0, 10.0),
        # 相对站立环境比例：2%的环境保持静止（用于训练站立稳定性）
        rel_standing_envs=0.02,
        # 相对朝向环境比例：100%的环境使用朝向控制
        rel_heading_envs=1.0,
        # 是否启用朝向命令：True表示控制机器人朝向
        heading_command=True,
        # 朝向控制刚度：0.5，控制机器人朝向目标的速度
        heading_control_stiffness=0.5,
        # 是否显示调试可视化
        debug_vis=True,
        # 速度命令范围
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0),  # x方向线速度：0到1 m/s（前进）
            lin_vel_y=(-0.2, 0.2),  # y方向线速度：-0.2到0.2 m/s（侧向）
            ang_vel_z=(0.0, 0.0),  # z方向角速度：0 rad/s（不旋转）
            heading=(0.0, 0.0),  # 朝向角度：0 rad（不改变朝向）
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # 关节位置动作配置：控制机器人的关节位置
    JointPositionAction = mdp.JointPositionActionCfg(
        # 目标资产名称
        asset_name="robot",
        # 控制的关节名称：使用正则表达式匹配
        # ".*an.*" - 匹配所有包含"an"的关节（如ankle）
        # ".*kn.*" - 匹配所有包含"kn"的关节（如knee）
        # ".*hip.*" - 匹配所有包含"hip"的关节（如hip）
        joint_names=[".*an.*", ".*kn.*", ".*hip.*"],
        # 动作缩放因子：0.5，将动作范围缩小到50%
        scale=0.5,
        # 使用默认偏移：True表示动作相对于默认关节位置
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # 基座速度/角速度（在机体坐标系下）
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))

        # # 基座姿态四元数
        # root_quat_w = ObsTerm(func=mdp.root_quat_w, scale=0.5, noise=Unoise(n_min=-0.02, n_max=0.02))

        # # 基座高度（与站立/摔倒相关）
        # base_pos_z = ObsTerm(func=mdp.base_pos_z, scale=1.0)

        # 投影重力（有助于判断朝向与坡度）
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))

        # 当前速度命令（要被跟踪）
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

        # 关节相对位置与速度（相对于默认姿态或限位归一化）
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.5, n_max=0.5))

        # 上一步动作（可帮助策略平滑）
        last_action = ObsTerm(func=mdp.last_action)

        # 足端接触力/接触标志（两只脚），有助于判断支撑相
        # foot_contact_forces = ObsTerm(
        #     func=mdp.contact_forces,
        #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*(an|foot).*")},
        #     noise=Unoise(n_min=-1e-3, n_max=1e-3),
        # )

        def __post_init__(self):
            # 历史长度：保留5个时间步的历史观测
            self.history_length = 5
            # 启用观测损坏：添加噪声增强鲁棒性
            self.enable_corruption = True
            # 拼接所有观测项：将所有观测项连接成一个向量
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- 任务目标（主要驱动项）
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=10.0,  # 主目标：速度跟踪（正）
        params={"command_name": "base_velocity", "std": 0.5},  # std 用于归一化误差
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=10.0,  # 次要：角速度跟踪
        params={"command_name": "base_velocity", "std": 0.5},
    )

    # 小的生存奖励，避免频繁终止
    alive = RewTerm(func=mdp.is_alive, weight=0.02)

    # -- 姿态与稳定性（强约束）
    # 保持期望高度（对重、下半身机器人很重要）
    # base_height = RewTerm(func=mdp.base_height_l2, weight=-6, params={"target_height": 0.62})
    # 约束pelvis_link保持水平，惩罚上身倾斜
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-3.0,  # 惩罚权重，可根据训练效果调整
    )

    # 惩罚z方向线速度：防止机器人上下跳动
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    # 惩罚xy方向角速度：防止机器人前后/左右倾斜
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)

    # 惩罚髋关节偏离默认位置：限制非必要关节的偏移，保持自然姿态
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        # 应用于髋关节的y轴和r轴（侧向和旋转）
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_y", ".*_hip_r"])},
    )
    # 惩罚踝关节限位：防止踝关节超出安全范围
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        # 应用于踝关节的pitch和roll轴
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_an_p", ".*_an_r"])},
    )

    # -- 步态与脚相关（鼓励抬脚、防滑）
    # 奖励足部空中时间：鼓励双足机器人保持单脚支撑的步态
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            # 监测脚踝接触力（".*an_r.*"匹配所有脚踝）
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*an_r.*"),
            # 最大奖励的空中时间阈值：0.4秒
            "threshold": 0.4,
        },
    )
    # 步态奖励：鼓励符合期望的步态模式（交替抬脚）
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.5,
        params={
            "period": 0.8,  # 步态周期：0.8秒
            "offset": [0.0, 0.5],  # 两脚相位偏移：0.5表示交替（180度相位差）
            "threshold": 0.55,  # 支撑相阈值：55%的时间为支撑相
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*an_r.*"),
        },
    )
    # 足部离地高度奖励：鼓励抬脚到合适高度，避免拖地
    feet_clearance = RewTerm(
        func=mdp.foot_clearance_reward,
        weight=0.25,
        params={
            "std": 0.05,  # 标准差：用于奖励计算
            "tanh_mult": 2.0,  # tanh乘数：控制奖励曲线的陡峭程度
            "target_height": 0.08,  # 目标抬脚高度：8厘米
            "asset_cfg": SceneEntityCfg("robot", body_names=".*an_r.*"),
        },
    )
    # 惩罚足部滑动：防止脚在地面上滑动
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*an_r.*"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*an_r.*"),
        },
    )

    # -- 平滑、能耗与限制（小权重的负项）
    # 惩罚能耗：鼓励低能耗的运动，权重很小避免过度约束
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    # 惩罚关节速度：鼓励平滑的运动，避免抖动
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    # 惩罚关节加速度：进一步平滑运动
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # 惩罚动作变化率：鼓励动作平滑，避免突变
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)

    # -- other
    # undesired_contacts = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-1,
    #     params={
    #         "threshold": 1,
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*an.*).*"]),
    #     },
    # )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # 超时终止：达到最大episode长度时终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 基座高度过低终止（已注释）：如果机器人高度低于阈值则终止
    # base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.5})
    # 姿态异常终止：如果机器人倾斜角度超过限制则终止
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})  # 限制角度：0.8弧度（约46度）
    # 基座接触终止（已注释）：如果基座与地面接触则终止（防止摔倒）
    # base_contact = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis_link"), "threshold": 1.0},
    # )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # 地形等级课程学习：随着训练进行，逐步增加地形难度
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    # 速度命令等级课程学习（已注释）：逐步增加速度命令的难度
    # lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # 通用设置
        # 动作降采样：每4个物理步骤执行一次动作（提高训练效率）
        self.decimation = 4
        # episode长度：每个episode持续20秒
        self.episode_length_s = 20.0
        # 仿真设置
        # 物理时间步：0.005秒（200Hz）
        self.sim.dt = 0.005
        # 渲染间隔：与decimation相同，每4个步骤渲染一次
        self.sim.render_interval = self.decimation
        # 物理材质：使用地形配置中的材质
        self.sim.physics_material = self.scene.terrain.physics_material
        # GPU最大刚体补丁数：设置PhysX GPU加速的最大补丁数量
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # 更新传感器更新周期
        # 所有传感器基于最小更新周期（物理更新周期）进行更新
        self.scene.contact_forces.update_period = self.sim.dt
        # 高度扫描仪更新周期（已注释）
        # self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # 检查是否启用了地形等级课程学习
        # 如果启用，则在地形生成器中启用课程学习
        # 这会生成难度递增的地形，有助于训练
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """测试/演示环境配置：用于评估训练好的策略"""

    def __post_init__(self):
        super().__post_init__()
        # 环境数量：测试时使用32个环境（比训练时少，提高性能）
        self.scene.num_envs = 32
        # 地形网格：2行 × 10列，用于测试（比训练时简单）
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
