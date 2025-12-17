import gymnasium as gym

gym.register(
    id="SZAR-humanoid-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"manager_based_tutorial.tasks.locomotion.follow_velocity_env_cfg:RobotEnvCfg",
        "rsl_rl_cfg_entry_point": f"manager_based_tutorial.tasks.locomotion.agents.rsl_rl_ppo_cfg:HumanoidRoughPPORunnerCfg",
    },
)
