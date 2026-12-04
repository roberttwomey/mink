"""UFACTORY Lite 6 (no gripper) following a draggable target.

Run on macOS with:  mjpython examples/arm_lite6.py
Double-click the red target box, then Ctrl+right-drag to move it and
Ctrl+left-drag to rotate it.

Set up the way you would for streaming joints to a real Lite 6:
  - joint position limits from the model,
  - joint velocity limits (the Lite 6 tops out at 180 deg/s per joint),
  - a workspace box that clamps the target (the hard guarantee),
  - joint5 limited to about +-92 deg, where the flange meets the forearm,
  - collision avoidance between the arm links and the floor, and between
    non-adjacent links (elbow, shoulder and wrist against the base, forearm
    against the upper arm), including the webcam on the flange (a cylinder,
    see CAMERA_MOUNTED). It is a backstop: it is linearized per closest
    point, so a target held in collision can let a mesh creep a little in,
  - a small posture task that keeps the solution near the start pose (UFACTORY's
    Initial Position) and damps motion
    near singularities (the Lite 6 has 6 DOF, so there is no redundancy).
The solved joint angles each tick are configuration.q[:6] (radians, joint1..6).
arm_lite6_stream.py reuses build_ik() and clamp_target() to drive a real arm.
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

# Webcam (Razer Kiyo Pro Ultra) on the flange: a cylinder on the flange axis,
# 3 in long from the flange face and 3.5 in across. Set CAMERA_MOUNTED = False
# if it is taken off.
CAMERA_MOUNTED = True
CAMERA_GEOM = "camera_c"
CAMERA_LENGTH = 3.0 * 0.0254  # m
CAMERA_RADIUS = 3.5 * 0.0254 / 2  # m

# Workspace box for the flange target, in metres (robot base frame). The Lite 6
# reaches about 0.44 m; the clamp is what keeps the tool off the table. With the
# camera on, the flange stays high enough that a downward-pointing camera keeps
# 4 cm off the table.
X_LIMITS = (-0.45, 0.45)
Y_LIMITS = (-0.45, 0.45)
Z_LIMITS = (0.12 if CAMERA_MOUNTED else 0.08, 0.65)

J5_LIMIT = 1.6  # rad (~92 deg); see load_model().

# UFACTORY's "Initial Position" for the Lite 6 (UFACTORY Studio): flange at
# (0.2, 0, 0.2) m pointing straight down. Both Lite 6 examples start here.
INITIAL_POSITION_DEG = (0.0, 9.9, 31.8, 0.0, 21.9, 0.0)
INITIAL_POSITION = np.radians(INITIAL_POSITION_DEG)


@dataclass
class Lite6IK:
    model: mujoco.MjModel
    configuration: mink.Configuration
    end_effector_task: mink.FrameTask
    posture_task: mink.PostureTask
    tasks: list
    limits: list


def load_model(camera: bool = CAMERA_MOUNTED) -> mujoco.MjModel:
    if camera:
        spec = mujoco.MjSpec.from_file(_XML.as_posix())
        geom = spec.body("link6").add_geom()
        geom.name = CAMERA_GEOM
        geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        geom.size = [CAMERA_RADIUS, CAMERA_LENGTH / 2, 0.0]  # radius, half-length
        geom.pos = [0.0, 0.0, CAMERA_LENGTH / 2]  # flange face to 3 in out
        geom.rgba = [0.1, 0.1, 0.1, 1.0]
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(_XML.as_posix())
    # The flange (link6) folds into the forearm (link4) once |joint5| passes about
    # 92 deg; the model's +-124 deg range allows up to 23 mm of overlap. Their gap
    # is only ~5 mm at any joint5, too tight for distance-based avoidance, and it
    # depends on joint5 alone, so an exact joint limit is the right fix.
    model.jnt_range[model.joint("joint5").id] = (-J5_LIMIT, J5_LIMIT)
    return model


def build_ik(
    model: mujoco.MjModel,
    max_joint_vel: float = MAX_JOINT_VEL,
    tool_geoms: tuple[str, ...] | None = None,
) -> Lite6IK:
    """tool_geoms: names of extra collision geoms on link6. By default, the camera
    if the model has one."""
    if tool_geoms is None:
        has_camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, CAMERA_GEOM) >= 0
        tool_geoms = (CAMERA_GEOM,) if has_camera else ()
    configuration = mink.Configuration(model)

    end_effector_task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1e-6,
    )
    posture_task = mink.PostureTask(model, cost=1e-2)

    # Only the *_c geoms (convex hulls) collide; the visual meshes have
    # contype/conaffinity 0. Adjacent links are never paired: they always touch.
    upper_arm = ["link2_c", "link3_c"]
    forearm = ["link4_c", "link5_c", "link6_c"]
    base = ["link_base_c", "link1_c"]
    tool = list(tool_geoms)
    # Pairs with room to spare at home get a 30 mm margin.
    wide_pairs = [
        (upper_arm + forearm, ["floor"]),
        (["link3_c"], base),  # elbow dropped beside the base
        (forearm, base),  # wrist/flange folded onto the base
    ]
    # The tool (camera) is large and swings wide when the wrist turns, so the
    # linearized check lets it creep further: give it a bigger margin.
    tool_pairs = [(tool, ["floor"] + base)] if tool else []
    # Pairs that sit close together in normal poses get a 10 mm margin.
    tight_pairs = [
        (["link2_c"], ["link_base_c"]),  # shoulder swung down onto the base
        (forearm, ["link2_c"]),  # elbow folded shut (joint3 near 300 deg)
    ]
    if tool:
        tight_pairs.append((tool, ["link2_c", "link3_c", "link4_c"]))  # tool vs arm

    limits = [
        mink.ConfigurationLimit(model=model),
        mink.VelocityLimit(model, {name: max_joint_vel for name in JOINT_NAMES}),
        mink.CollisionAvoidanceLimit(
            model=model,
            geom_pairs=wide_pairs,
            gain=0.3,  # close at most 30% of the remaining gap per step
            minimum_distance_from_collisions=0.03,
            collision_detection_distance=0.1,
        ),
        *(
            [mink.CollisionAvoidanceLimit(
                model=model,
                geom_pairs=tool_pairs,
                gain=0.3,
                minimum_distance_from_collisions=0.05,
                collision_detection_distance=0.15,
            )]
            if tool_pairs else []
        ),
        # At home the elbow (link4-link2) and shoulder (link2-base) gaps are only
        # 35 and 46 mm, so a 30 mm margin would stiffen ordinary motion.
        mink.CollisionAvoidanceLimit(
            model=model,
            geom_pairs=tight_pairs,
            gain=0.3,
            minimum_distance_from_collisions=0.01,
            collision_detection_distance=0.06,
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

        ik.configuration.update(INITIAL_POSITION)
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
