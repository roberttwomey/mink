"""UFACTORY xArm 7 (arm only, no hand) following a draggable target.

Run on macOS with:  mjpython examples/arm_xarm7.py
Double-click the red target box, then Ctrl+right-drag to move it and
Ctrl+left-drag to rotate it.

Set up the way you would for streaming joints to a real xArm 7:
  - joint position limits from the model,
  - joint velocity limits (the xArm 7 tops out at 180 deg/s per joint),
  - a workspace box that clamps the target (the hard guarantee),
  - collision avoidance between the wrist/forearm and the floor and base
    (a backstop: it is linearized per closest point, so a target held below
    the floor can still let a rotating mesh creep a little past it),
  - a posture task that keeps the redundant 7th DOF (elbow) near home.
The solved joint angles each tick are configuration.q[:7] (radians, joint1..7).
arm_xarm7_stream.py reuses build_ik() and clamp_target() to drive a real arm.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from loop_rate_limiters import RateLimiter

import mink

_HERE = Path(__file__).parent
_XML = _HERE / "ufactory_xarm7" / "scene.xml"

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
MAX_JOINT_VEL = np.pi  # rad/s; lower this for a cautious first run on hardware.

# Workspace box for the flange target, in metres (robot base frame). The clamp is
# what keeps the tool off the table; adjust to your cell.
X_LIMITS = (-0.7, 0.7)
Y_LIMITS = (-0.7, 0.7)
Z_LIMITS = (0.10, 0.9)


@dataclass
class XArm7IK:
    model: mujoco.MjModel
    configuration: mink.Configuration
    end_effector_task: mink.FrameTask
    posture_task: mink.PostureTask
    tasks: list
    limits: list


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(_XML.as_posix())


def build_ik(
    model: mujoco.MjModel, max_joint_vel: float = MAX_JOINT_VEL
) -> XArm7IK:
    configuration = mink.Configuration(model)

    end_effector_task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1e-6,
    )
    # Small cost: resolves the 7th-DOF redundancy toward the posture target
    # without fighting the end-effector task.
    posture_task = mink.PostureTask(model, cost=1e-2)

    # The xArm 7 link geoms are unnamed, so collect them by body.
    wrist = mink.get_subtree_geom_ids(model, model.body("link5").id)
    base = mink.get_body_geom_ids(model, model.body("link_base").id) + (
        mink.get_body_geom_ids(model, model.body("link1").id)
    )
    collision_pairs = [
        (wrist, ["floor"]),
        (wrist, base),
    ]

    limits = [
        mink.ConfigurationLimit(model=model),
        mink.VelocityLimit(model, {name: max_joint_vel for name in JOINT_NAMES}),
        mink.CollisionAvoidanceLimit(
            model=model,
            geom_pairs=collision_pairs,
            gain=0.3,  # close at most 30% of the remaining gap per step
            minimum_distance_from_collisions=0.05,
            collision_detection_distance=0.15,
        ),
    ]
    return XArm7IK(
        model=model,
        configuration=configuration,
        end_effector_task=end_effector_task,
        posture_task=posture_task,
        tasks=[end_effector_task, posture_task],
        limits=limits,
    )


def clamp_target(T: mink.SE3) -> mink.SE3:
    # Clip the position only. (mink's SE3.clamp() round-trips the rotation through
    # roll/pitch/yaw even with no rotation limits, which returns NaN when the tool
    # points exactly horizontal, at pitch +-90 deg.)
    lo, hi = np.array([X_LIMITS, Y_LIMITS, Z_LIMITS]).T
    return mink.SE3.from_rotation_and_translation(
        T.rotation(), np.clip(T.translation(), lo, hi)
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

            # q = ik.configuration.q[:7]  # <- stream these to the robot (servo mode)

            viewer.sync()
            rate.sleep()
