"""UFACTORY Lite 6 (no gripper) following a draggable target.

Run on macOS with:  mjpython examples/arm_lite6.py
Double-click the red target box, then Ctrl+right-drag to move it and
Ctrl+left-drag to rotate it.

Set up the way you would for streaming joints to a real Lite 6:
  - joint position limits from the model,
  - joint velocity limits (the Lite 6 tops out at 180 deg/s per joint),
  - a workspace box that clamps the target (the hard guarantee),
  - collision avoidance between the forearm/wrist and the floor and base
    (a backstop: it is linearized per closest point, so a target held below
    the floor can still let a rotating mesh creep a little past it),
  - a small posture task that keeps the solution near home and damps motion
    near singularities (the Lite 6 has 6 DOF, so there is no redundancy).
The solved joint angles each tick are configuration.q[:6] (radians, joint1..6).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from loop_rate_limiters import RateLimiter

import mink

_HERE = Path(__file__).parent
_XML = _HERE / "ufactory_lite6" / "scene.xml"

JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]
MAX_JOINT_VEL = np.pi  # rad/s; lower this for a cautious first run on hardware.

# Workspace box for the flange target, in metres (robot base frame). The Lite 6
# reaches about 0.44 m; the clamp is what keeps the tool off the table.
X_LIMITS = (-0.45, 0.45)
Y_LIMITS = (-0.45, 0.45)
Z_LIMITS = (0.08, 0.65)


@dataclass
class Lite6IK:
    model: mujoco.MjModel
    configuration: mink.Configuration
    end_effector_task: mink.FrameTask
    posture_task: mink.PostureTask
    tasks: list
    limits: list


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(_XML.as_posix())


def build_ik(model: mujoco.MjModel, max_joint_vel: float = MAX_JOINT_VEL) -> Lite6IK:
    configuration = mink.Configuration(model)

    end_effector_task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1e-6,
    )
    posture_task = mink.PostureTask(model, cost=1e-2)

    # Only the *_c geoms collide; the visual meshes have contype/conaffinity 0.
    forearm = ["link4_c", "link5_c", "link6_c"]
    base = ["link_base_c", "link1_c"]
    collision_pairs = [
        (forearm, ["floor"]),
        (forearm, base),
    ]

    limits = [
        mink.ConfigurationLimit(model=model),
        mink.VelocityLimit(model, {name: max_joint_vel for name in JOINT_NAMES}),
        mink.CollisionAvoidanceLimit(
            model=model,
            geom_pairs=collision_pairs,
            gain=0.3,  # close at most 30% of the remaining gap per step
            minimum_distance_from_collisions=0.03,
            collision_detection_distance=0.1,
        ),
    ]
    return Lite6IK(
        model=model,
        configuration=configuration,
        end_effector_task=end_effector_task,
        posture_task=posture_task,
        tasks=[end_effector_task, posture_task],
        limits=limits,
    )


def clamp_target(T: mink.SE3) -> mink.SE3:
    return T.clamp(
        x_translation=X_LIMITS, y_translation=Y_LIMITS, z_translation=Z_LIMITS
    )


if __name__ == "__main__":
    ik = build_ik(load_model())
    model = ik.configuration.model
    data = ik.configuration.data
    solver = "daqp"

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        ik.configuration.update_from_keyframe("home")
        ik.posture_task.set_target(ik.configuration.q)

        # Start the target on the current end-effector pose.
        mink.move_mocap_to_frame(model, data, "target", "attachment_site", "site")

        rate = RateLimiter(frequency=200.0, warn=False)
        while viewer.is_running():
            T_wt = mink.SE3.from_mocap_name(model, data, "target")
            ik.end_effector_task.set_target(clamp_target(T_wt))

            vel = mink.solve_ik(
                ik.configuration, ik.tasks, rate.dt, solver, damping=1e-3,
                limits=ik.limits,
            )
            ik.configuration.integrate_inplace(vel, rate.dt)
            mujoco.mj_camlight(model, data)

            # q = ik.configuration.q[:6]  # <- stream these to the robot (servo mode)

            viewer.sync()
            rate.sleep()
