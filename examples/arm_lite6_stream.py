"""Stream mink IK joint angles to a real UFACTORY Lite 6 (servo mode).

    mjpython examples/arm_lite6_stream.py 192.168.4.16
    mjpython examples/arm_lite6_stream.py --dry-run          # no robot needed

By default the arm first moves slowly (20 deg/s) to UFACTORY's Initial Position,
J = (0, 9.9, 31.8, 0, 21.9, 0) deg, after you confirm; use --start current to
stream from wherever it is instead. Then drag the red target box in the viewer
(double-click it, then Ctrl+right-drag to move, Ctrl+left-drag to rotate).

The IK is arm_lite6.py's: joint5 limited to about +-92 deg (where the flange meets
the forearm), self-collision and floor avoidance, and a workspace box. The
streaming, its safety layers and the options are in ufactory_stream.py.
On exit the arm is put back in position mode (mode 0); it is not moved home.

FIRST RUN ON HARDWARE: keep the default (slow) speed, keep a hand on the e-stop,
and make sure the workspace box in arm_lite6.py (Z_LIMITS) clears your table.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from arm_lite6 import INITIAL_POSITION, build_ik, clamp_target, load_model  # noqa: E402
from ufactory_stream import RobotSpec, run  # noqa: E402

LITE6_DEVICE_TYPE = 9  # what the xArm SDK reports for a Lite 6


def check_arm(arm):
    if arm.axis != 6:
        return f"reports {arm.axis} axes."
    if arm.device_type != LITE6_DEVICE_TYPE:
        # The xArm 6 and 850 also have 6 axes but different kinematics.
        return f"reports device type {arm.device_type}, not a Lite 6."
    return None


LITE6 = RobotSpec(
    name="Lite 6",
    n_joints=6,
    max_joint_speed_deg=180.0,
    load_model=load_model,
    build_ik=build_ik,
    clamp_target=clamp_target,
    check_arm=check_arm,
    home=INITIAL_POSITION,
    home_name="the Initial Position",
    default_start="home",
)

if __name__ == "__main__":
    run(LITE6, __doc__)
