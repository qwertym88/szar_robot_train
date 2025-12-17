# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for szar humanoid robots.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ActuatorNetMLPCfg, DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

ASSET_ROOT_DIR = "/home/qwertym/Desktop/usd_model/robot"

##
# Configuration - Actuators.
##

SZAR_HUMANOID_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_ROOT_DIR}/robot.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # checked in gazebo: 0.6584
        pos=(0.0, 0.0, 0.66),
        joint_pos={
            ".*_hip_p": -0.687928,
            ".*_hip_r": 0.0,
            ".*_hip_y": 0.0,
            ".*_kn_p": 1.157549,
            ".*_an_p": -0.469621,
            ".*_an_r": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_p",
                ".*_hip_r",
                ".*_hip_y",
                ".*_kn_p",
            ],
            effort_limit=133,
            velocity_limit=100.0,
            stiffness={
                ".*_hip_y": 150.0,
                ".*_hip_r": 150.0,
                ".*_hip_p": 200.0,
                ".*_kn_p": 200.0,
            },
            damping={
                ".*_hip_y": 5.0,
                ".*_hip_r": 5.0,
                ".*_hip_p": 5.0,
                ".*_kn_p": 5.0,
            },
            armature={
                ".*_hip_.*": 0.01,
                ".*_kn_.*": 0.01,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit=13.5,
            joint_names_expr=[".*_an_p", ".*_an_r"],
            stiffness=20.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)
"""Configuration for the Unitree G1 23DOF Humanoid robot."""
